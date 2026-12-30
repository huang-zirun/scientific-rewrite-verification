#!/usr/bin/env python3
"""Compute verified Tier-1 revision statistics from cached data (zero retraining):
1. Exact paper-ID intersection matrix across all splits + license breakdown.
2. Exact 36-item Ours(Full) and 180-item Human x Gemini-Judge 2x2 matrices + Wilson 95% CIs.
3. Exact paper-clustered bootstrap 95% CIs (10,000 resamples by paper_id) for Economics Test
   (225 paragraphs / 150 papers) and Four-Discipline Test (240 / 240), plus paired deltas.
4. Exact Table 10 Fisher exact test effect sizes (risk difference + 95% CI, Haldane OR + 95% CI).
5. Exact multi-stage retry funnel counts across all 2,768 test sentence units.
6. Exact Dev high-edit-rate (*_cross) negative accuracy and 430-pair edit-rate statistics.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import fisher_exact

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
W = ROOT / "work"
V1 = W / "261117-英文经管HIP微调与双层解码"
MD = W / "261117-跨学科定量实证语料扩充与微调"
AV = W / "261117-学术版DeBERTa核查模型微调与实测"
EXP24 = W / "261124-ACL2027保真改写论文补实验"

sys.path.insert(0, str(ROOT / "src" / "verifiers"))
sys.path.insert(0, str(V1 / "src" / "modeling"))
from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from tier1_symbolic_en import compute_net_change_rate  # noqa: E402


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def pair_sha1(src: str, rew: str) -> str:
    return hashlib.sha1((src.strip() + "\n<SEP>\n" + rew.strip()).encode("utf-8")).hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(p * 100, 2), round(max(0.0, center - half) * 100, 2), round(min(1.0, center + half) * 100, 2)


def norm_paper_id(row: Dict[str, Any]) -> str:
    for k in ("doc_id", "arxiv_id"):
        v = row.get(k)
        if v is not None and str(v).strip():
            s = str(v).strip()
            if s.startswith("arxiv:"):
                s = s[len("arxiv:"):]
            return s
    raise ValueError(f"No doc_id/arxiv_id in {list(row.keys())}")


def read_xlsx(path: Path) -> List[Dict[str, str]]:
    with zipfile.ZipFile(path) as z:
        ss: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in root.findall("m:si", ns):
                ss.append("".join(t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")))
        root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        rows: List[Dict[str, str]] = []
        for row in root.findall(".//m:sheetData/m:row", ns):
            vals: Dict[str, str] = {}
            for c in row.findall("m:c", ns):
                ref = "".join(ch for ch in c.attrib["r"] if ch.isalpha())
                t = c.attrib.get("t")
                v = c.find("m:v", ns)
                if v is None:
                    is_el = c.find("m:is", ns)
                    val = "".join(x.text or "" for x in is_el.iter()) if is_el is not None else ""
                else:
                    val = ss[int(v.text)] if t == "s" else (v.text or "")
                vals[ref] = val
            rows.append(vals)
        return rows


def compute_paper_overlap_and_licenses() -> Dict[str, Any]:
    split_files = {
        "Rewriter_Train": MD / "data" / "train_quant_multidomain_en.jsonl",
        "Rewriter_Dev_Pairs": MD / "data" / "dev_quant_multidomain_en.jsonl",
        "Rewriter_Dev_Human": MD / "data" / "raw_dev_multidomain.jsonl",
        "FourDisc_Test": MD / "data" / "test_quant_multidomain_en.jsonl",
        "Econ_Test": V1 / "data" / "frozen_test_en.jsonl",
        "Econ_Calib": V1 / "data" / "raw_dev_sources_140.jsonl",
        "Indep_Train": ROOT / "internal_only" / "training_data" / "indep_detector_data" / "train_indep_longcat_en.jsonl",
        "Indep_Dev": ROOT / "internal_only" / "training_data" / "indep_detector_data" / "dev_indep_longcat_en.jsonl",
    }
    raw_sets: Dict[str, set[str]] = {}
    licenses: Counter[str] = Counter()
    seen_paper_license: Dict[str, str] = {}
    for name, path in split_files.items():
        rows = load_jsonl(path)
        ids = set()
        for r in rows:
            pid = norm_paper_id(r)
            ids.add(pid)
            lic = r.get("license")
            if lic and pid not in seen_paper_license:
                seen_paper_license[pid] = str(lic)
        raw_sets[name] = ids

    # Check raw_train_multidomain for licenses of train papers too
    for p in (MD / "data" / "raw_train_multidomain.jsonl", V1 / "data" / "raw_train_sources.jsonl"):
        if p.exists():
            for r in load_jsonl(p):
                pid = norm_paper_id(r)
                lic = r.get("license")
                if lic and pid not in seen_paper_license:
                    seen_paper_license[pid] = str(lic)

    # Combine Rewriter Dev = Dev_Pairs U Dev_Human, Indep = Indep_Train U Indep_Dev
    main_splits = {
        "Rewriter Train": raw_sets["Rewriter_Train"],
        "Rewriter Dev": raw_sets["Rewriter_Dev_Pairs"] | raw_sets["Rewriter_Dev_Human"],
        "Four-Disc Test": raw_sets["FourDisc_Test"],
        "Econ Test": raw_sets["Econ_Test"],
        "Econ Calib": raw_sets["Econ_Calib"],
        "Indep Detector": raw_sets["Indep_Train"] | raw_sets["Indep_Dev"],
    }
    names = list(main_splits.keys())
    matrix: Dict[str, Dict[str, int]] = {}
    for a in names:
        matrix[a] = {}
        for b in names:
            matrix[a][b] = len(main_splits[a] & main_splits[b])

    all_unique = set().union(*main_splits.values())

    # Match 430 perturbation pairs back to test papers by substring
    pert_rows = load_jsonl(EXP24 / "main" / "perturbation_430_pairs.jsonl")
    econ_test_rows = load_jsonl(V1 / "data" / "frozen_test_en.jsonl")
    md_test_rows = load_jsonl(MD / "data" / "test_quant_multidomain_en.jsonl")
    econ_texts = [(norm_paper_id(r), r["human_text"]) for r in econ_test_rows]
    md_texts = [(norm_paper_id(r), r["human_text"]) for r in md_test_rows]
    pert_econ_ids: set[str] = set()
    pert_md_ids: set[str] = set()
    pert_unmatched = 0
    for pr in pert_rows:
        s = pr["source"].strip()
        hit = False
        for pid, ht in econ_texts:
            if s in ht:
                pert_econ_ids.add(pid)
                hit = True
                break
        if not hit:
            for pid, ht in md_texts:
                if s in ht:
                    pert_md_ids.add(pid)
                    hit = True
                    break
        if not hit:
            pert_unmatched += 1

    # Also check licenses across all unique papers
    for pid in all_unique:
        licenses[seen_paper_license.get(pid, "unspecified_or_arxiv_default")] += 1

    # Check Indep_Train & Indep_Dev disjointness
    indep_tr_dv_overlap = len(raw_sets["Indep_Train"] & raw_sets["Indep_Dev"])

    return {
        "split_sizes": {k: len(v) for k, v in main_splits.items()},
        "subsplit_sizes": {k: len(v) for k, v in raw_sets.items()},
        "indep_train_dev_overlap": indep_tr_dv_overlap,
        "unique_total_papers": len(all_unique),
        "matrix": matrix,
        "perturbation_430_paper_sources": {
            "econ_test_papers": len(pert_econ_ids),
            "fourdisc_test_papers": len(pert_md_ids),
            "unique_test_papers": len(pert_econ_ids | pert_md_ids),
            "unmatched_canonical_or_cleaned": pert_unmatched,
        },
        "license_counts_unique_papers": dict(licenses.most_common()),
    }


def compute_human_vs_judge_2x2() -> Dict[str, Any]:
    key_main = {x["item"]: x for x in json.loads((EXP24 / "annotation/_key/key_main.json").read_text())}
    key_rev = {x["item"]: x for x in json.loads((EXP24 / "annotation/_key/key_reval_54.json").read_text())}

    def load_hum(xlsx_path: Path) -> Dict[str, Tuple[str, str]]:
        rows = read_xlsx(xlsx_path)
        hdr = rows[0]
        ci = [k for k, v in hdr.items() if v == "ITEM"][0]
        cf = [k for k, v in hdr.items() if v == "FAITHFUL"][0]
        cu = [k for k, v in hdr.items() if v == "USABLE"][0]
        return {r[ci]: (r.get(cf, "").strip(), r.get(cu, "").strip()) for r in rows[1:] if ci in r and r[ci]}

    hum_main = load_hum(EXP24 / "annotation/annotation_main.xlsx")
    hum_rev = load_hum(EXP24 / "annotation/annotation_reval_54.xlsx")

    def load_jdg(jsonl_path: Path) -> Dict[str, Tuple[str, str]]:
        out = {}
        for r in load_jsonl(jsonl_path):
            out[r["item_id"]] = (r["FAITHFUL"], r["USABLE"])
        return out

    jdg_main = load_jdg(EXP24 / "baselines/results/blind_judge/annotation_main_judge_agy_gemini-4-neon-medium.jsonl")
    jdg_rev = load_jdg(EXP24 / "baselines/results/blind_judge/annotation_reval_54_judge_agy_gemini-4-neon-medium.jsonl")

    def summarize_pairs(items: List[Tuple[str, str, str, str]]) -> Dict[str, Any]:
        # items: (hf, hu, jf, ju)
        cf = Counter((hf, jf) for hf, _, jf, _ in items)
        cu = Counter((hu, ju) for _, hu, _, ju in items)
        n = len(items)
        hf_y = sum(1 for hf, _, _, _ in items if hf == "Y")
        jf_y = sum(1 for _, _, jf, _ in items if jf == "Y")
        hu_y = sum(1 for _, hu, _, _ in items if hu == "Y")
        ju_y = sum(1 for _, _, _, ju in items if ju == "Y")
        return {
            "n": n,
            "human_faithful": {"k": hf_y, "pct_ci95": wilson_ci(hf_y, n)},
            "judge_faithful": {"k": jf_y, "pct_ci95": wilson_ci(jf_y, n)},
            "faithful_2x2_HJ": {f"{a}_{b}": cf[(a, b)] for a in ("Y", "N") for b in ("Y", "N")},
            "faithful_agree_pct": round((cf[("Y", "Y")] + cf[("N", "N")]) / max(n, 1) * 100, 2),
            "human_usable": {"k": hu_y, "pct_ci95": wilson_ci(hu_y, n)},
            "judge_usable": {"k": ju_y, "pct_ci95": wilson_ci(ju_y, n)},
            "usable_2x2_HJ": {f"{a}_{b}": cu[(a, b)] for a in ("Y", "N") for b in ("Y", "N")},
            "usable_agree_pct": round((cu[("Y", "Y")] + cu[("N", "N")]) / max(n, 1) * 100, 2),
            "usable_same_sample_gap_pp": round((ju_y - hu_y) / max(n, 1) * 100, 2),
        }

    ours_full_items = [
        (*hum_rev[it], *jdg_rev[it]) for it, m in key_rev.items() if m["system"] == "ours_three_tier"
    ]
    main_items = [(*hum_main[it], *jdg_main[it]) for it in key_main]
    pooled_180 = main_items + ours_full_items

    by_sys: Dict[str, Any] = {}
    for sys_name in sorted({m["system"] for m in key_main.values()}):
        its = [(*hum_main[it], *jdg_main[it]) for it, m in key_main.items() if m["system"] == sys_name]
        by_sys[sys_name] = summarize_pairs(its)
    by_sys["ours_three_tier"] = summarize_pairs(ours_full_items)

    return {
        "ours_full_36": summarize_pairs(ours_full_items),
        "main_144": summarize_pairs(main_items),
        "pooled_180": summarize_pairs(pooled_180),
        "by_system": by_sys,
    }


def compute_clustered_bootstrap_and_coupling() -> Dict[str, Any]:
    # Map eval_id -> paper_id for Econ (225 rows / 150 papers) and Four-Disc (240 / 240)
    econ_src = load_jsonl(V1 / "data" / "frozen_test_en.jsonl")
    md_src = load_jsonl(MD / "data" / "test_quant_multidomain_en.jsonl")

    # Build input_text -> paper_id map
    econ_in2pid: Dict[str, str] = {}
    for r in econ_src:
        pid = norm_paper_id(r)
        for k in ("ai_h2l_text", "ai_gen_text"):
            if r.get(k):
                econ_in2pid[r[k].strip()] = pid
    md_in2pid: Dict[str, str] = {}
    for r in md_src:
        pid = norm_paper_id(r)
        for k in ("ai_h2l_text", "ai_gen_text"):
            if r.get(k):
                md_in2pid[r[k].strip()] = pid

    # Load detector score caches and thresholds from panel_metrics_full.json
    pm = json.loads((EXP24 / "detectors/results/panel_metrics_full.json").read_text())
    score_caches: Dict[str, Dict[str, float]] = {}
    for slot in ("indep_roberta_large", "adaptive_roberta_large", "indomain_roberta_large", "desklib_academic"):
        p = EXP24 / "detectors/results/score_cache" / f"det_{slot}.json"
        score_caches[slot] = json.loads(p.read_text())["scores"]

    # Load Gemini full465 judge cache (seeding annotation_main first, matching run_full465_gemini_judge.py)
    judge_cache: Dict[str, Dict[str, Any]] = {}
    ann_rows = read_xlsx(EXP24 / "annotation/annotation_main.xlsx")
    ann_hdr = ann_rows[0]
    c_item = [k for k, v in ann_hdr.items() if v == "ITEM"][0]
    c_src = [k for k, v in ann_hdr.items() if v.startswith("SOURCE")][0]
    c_rew = [k for k, v in ann_hdr.items() if v == "REWRITE"][0]
    ann_pair_by_id = {
        r[c_item]: pair_sha1(r.get(c_src, ""), r.get(c_rew, ""))
        for r in ann_rows[1:]
        if c_item in r and r[c_item]
    }
    for r in load_jsonl(EXP24 / "baselines/results/blind_judge/annotation_main_judge_agy_gemini-4-neon-medium.jsonl"):
        if r.get("api_ok") and r.get("item_id") in ann_pair_by_id:
            judge_cache[ann_pair_by_id[r["item_id"]]] = r
    for r in load_jsonl(EXP24 / "baselines/results/blind_judge/full465_gemini_4_neon_medium_cache.jsonl"):
        if r.get("api_ok") and r.get("pair_sha1"):
            judge_cache[r["pair_sha1"]] = r

    # System files
    V1G = V1 / "results" / "generations"
    MDG = MD / "results" / "generations"
    AVG = AV / "results" / "generations"
    BLG = EXP24 / "baselines" / "generations"
    TTG = EXP24 / "three_tier" / "generations"

    sys_files = {
        "econ": {
            "official_hip_r3": V1G / "official_hip_r3.jsonl",
            "official_hip_r1": V1G / "official_hip_r1.jsonl",
            "hip_bertscore": V1G / "depo_bertscore_soft.jsonl",
            "base_lora_only": MDG / "econ_v2_multidomain_sft_only.jsonl",
            "deepseek_prompt": BLG / "econ_inst_deepseek_prompt.jsonl",
            "deepseek_rd": BLG / "econ_inst_deepseek_twotier.jsonl",
            "ours_wo_critic": AVG / "econ_v2_acad_verifier_targeted_retry.jsonl",
            "ours_full": TTG / "econ_ours_three_tier.jsonl",
        },
        "md": {
            "official_hip_r3": MDG / "md_official_hip_r3.jsonl",
            "base_lora_only": MDG / "md_v2_multidomain_sft_only.jsonl",
            "deepseek_prompt": BLG / "md_inst_deepseek_prompt.jsonl",
            "deepseek_rd": BLG / "md_inst_deepseek_twotier.jsonl",
            "ours_wo_critic": AVG / "md_v2_acad_verifier_targeted_retry.jsonl",
            "ours_full": TTG / "md_ours_three_tier.jsonl",
        },
    }

    # Verify thresholds from dev human drafts (matching eval_panel_metrics.py)
    dev_h = {
        "econ": [r["human_text"] for r in load_jsonl(V1 / "data" / "raw_dev_sources_140.jsonl")],
        "md": [r["human_text"] for r in load_jsonl(MD / "data" / "raw_dev_multidomain.jsonl")],
    }
    taus: Dict[str, Dict[str, Dict[str, float]]] = {"econ": {}, "md": {}}
    for bench in ("econ", "md"):
        for slot, sc in score_caches.items():
            vals = np.asarray([sc[sha1(t)] for t in dev_h[bench]])
            taus[bench][slot] = {
                "5pct": float(np.quantile(vals, 0.95)),
                "1pct": float(np.quantile(vals, 0.99)),
            }

    # Build aligned records per bench & system
    in2pid_map = {"econ": econ_in2pid, "md": md_in2pid}
    records: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"econ": {}, "md": {}}
    for bench in ("econ", "md"):
        for sname, path in sys_files[bench].items():
            if not path.exists():
                continue
            rows = load_jsonl(path)
            recs = []
            for r in rows:
                src = r["input_text"]
                out = r["output_text"]
                pid = in2pid_map[bench].get(src.strip())
                if pid is None:
                    raise KeyError(f"Unmatched paper_id for {bench} {sname} {r.get('eval_id')}")
                zfc = audit_econ_rewrite(src, out, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption
                pk = pair_sha1(src, out)
                jv = judge_cache.get(pk)
                rec = {
                    "eval_id": r["eval_id"],
                    "paper_id": pid,
                    "subset": r.get("subset", "?"),
                    "zfc": bool(zfc),
                    "judge_f": (jv["FAITHFUL"] == "Y") if jv else None,
                    "judge_u": (jv["USABLE"] == "Y") if jv else None,
                    "det": {},
                }
                for slot, sc in score_caches.items():
                    so, sn = sc[sha1(src)], sc[sha1(out)]
                    rec["det"][slot] = {
                        "orig_flag5": so > taus[bench][slot]["5pct"],
                        "pass5": (sn <= taus[bench][slot]["5pct"]),
                        "orig_flag1": so > taus[bench][slot]["1pct"],
                        "pass1": (sn <= taus[bench][slot]["1pct"]),
                    }
                recs.append(rec)
            records[bench][sname] = recs

    # 1. Paper-clustered bootstrap (10,000 resamples) for key systems
    rng = np.random.default_rng(20261220)
    n_boot = 10000
    clustered_res: Dict[str, Any] = {}
    for bench in ("econ", "md"):
        ref_recs = records[bench]["ours_full"]
        pids = sorted({r["paper_id"] for r in ref_recs})
        pid_to_idx = defaultdict(list)
        for i, r in enumerate(ref_recs):
            pid_to_idx[r["paper_id"]].append(i)
        n_papers = len(pids)
        # Pre-sample cluster index draws: shape (n_boot, n_papers)
        boot_draws = rng.integers(0, n_papers, size=(n_boot, n_papers))
        # Build row-weight matrix: W[b, i] = how many times paper of row i is drawn in bootstrap b
        pid_idx_of_row = np.asarray([pids.index(r["paper_id"]) for r in ref_recs])
        # Compute counts of each paper per bootstrap draw
        paper_counts = np.zeros((n_boot, n_papers), dtype=np.int32)
        for j in range(n_papers):
            np.add.at(paper_counts, (np.arange(n_boot), boot_draws[:, j]), 1)
        row_weights = paper_counts[:, pid_idx_of_row]  # (n_boot, N)

        def boot_rate(num_vec: np.ndarray, den_vec: np.ndarray) -> Dict[str, Any]:
            obs_den = float(den_vec.sum())
            obs_num = float(num_vec.sum())
            obs = (obs_num / obs_den * 100.0) if obs_den > 0 else float("nan")
            b_num = row_weights @ num_vec
            b_den = row_weights @ den_vec
            valid = b_den > 0
            rates = np.where(valid, b_num / np.maximum(b_den, 1e-12) * 100.0, np.nan)
            lo, hi = np.nanpercentile(rates, [2.5, 97.5])
            return {"num": int(obs_num), "den": int(obs_den), "pct": round(obs, 1), "ci95": [round(float(lo), 1), round(float(hi), 1)]}

        def boot_diff(num_a: np.ndarray, den_a: np.ndarray, num_b: np.ndarray, den_b: np.ndarray) -> Dict[str, Any]:
            obs = (num_a.sum() / den_a.sum() - num_b.sum() / den_b.sum()) * 100.0
            ra = (row_weights @ num_a) / np.maximum(row_weights @ den_a, 1e-12)
            rb = (row_weights @ num_b) / np.maximum(row_weights @ den_b, 1e-12)
            diff = (ra - rb) * 100.0
            lo, hi = np.percentile(diff, [2.5, 97.5])
            return {"diff_pp": round(float(obs), 1), "ci95": [round(float(lo), 1), round(float(hi), 1)]}

        bench_out: Dict[str, Any] = {"n_paragraphs": len(ref_recs), "n_papers": n_papers, "systems": {}, "paired_diffs": {}}
        sys_vecs: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
        for sname in ("deepseek_prompt", "deepseek_rd", "ours_wo_critic", "ours_full"):
            recs = records[bench][sname]
            # Verify identical eval_id ordering
            assert [r["eval_id"] for r in recs] == [r["eval_id"] for r in ref_recs]
            assert all(r["judge_f"] is not None and r["judge_u"] is not None for r in recs), f"Missing judge verdict in {bench}/{sname}"
            ones = np.ones(len(recs), dtype=np.float64)
            zfc_v = np.asarray([1.0 if r["zfc"] else 0.0 for r in recs])
            jf_v = np.asarray([1.0 if r["judge_f"] else 0.0 for r in recs])
            ju_v = np.asarray([1.0 if r["judge_u"] else 0.0 for r in recs])
            entry: Dict[str, Any] = {
                "judge_faith": boot_rate(jf_v, ones),
                "judge_usab": boot_rate(ju_v, ones),
            }
            vecs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"judge_faith": (jf_v, ones), "judge_usab": (ju_v, ones)}
            for slot, short in (
                ("indep_roberta_large", "indep"),
                ("adaptive_roberta_large", "retrained"),
                ("indomain_roberta_large", "domain"),
                ("desklib_academic", "desklib"),
            ):
                f5 = np.asarray([1.0 if r["det"][slot]["orig_flag5"] else 0.0 for r in recs])
                p5 = np.asarray([1.0 if (r["det"][slot]["orig_flag5"] and r["det"][slot]["pass5"] and r["zfc"]) else 0.0 for r in recs])
                entry[f"{short}_pass5"] = boot_rate(p5, f5)
                vecs[f"{short}_pass5"] = (p5, f5)
                if slot in ("indep_roberta_large", "adaptive_roberta_large"):
                    f1 = np.asarray([1.0 if r["det"][slot]["orig_flag1"] else 0.0 for r in recs])
                    p1 = np.asarray([1.0 if (r["det"][slot]["orig_flag1"] and r["det"][slot]["pass1"] and r["zfc"]) else 0.0 for r in recs])
                    entry[f"{short}_pass1"] = boot_rate(p1, f1)
                    vecs[f"{short}_pass1"] = (p1, f1)
            bench_out["systems"][sname] = entry
            sys_vecs[sname] = vecs

        for mkey in ("indep_pass5", "retrained_pass5", "domain_pass5", "judge_faith", "judge_usab"):
            bench_out["paired_diffs"][f"ours_full_minus_deepseek_rd__{mkey}"] = boot_diff(
                *sys_vecs["ours_full"][mkey], *sys_vecs["deepseek_rd"][mkey]
            )
            bench_out["paired_diffs"][f"ours_full_minus_ours_wo_critic__{mkey}"] = boot_diff(
                *sys_vecs["ours_full"][mkey], *sys_vecs["ours_wo_critic"][mkey]
            )
        clustered_res[bench] = bench_out

    # 2. Table 10 Fisher exact test effect sizes (risk difference + 95% Newcombe/Wald + Haldane OR + 95% CI)
    coupling_rows = [
        ("econ", "indep_roberta_large", "official_hip_r1"),
        ("econ", "indep_roberta_large", "official_hip_r3"),
        ("econ", "indep_roberta_large", "hip_bertscore"),
        ("econ", "indep_roberta_large", "base_lora_only"),
        ("md", "indep_roberta_large", "official_hip_r3"),
        ("md", "indep_roberta_large", "base_lora_only"),
        ("econ", "indomain_roberta_large", "official_hip_r3"),
        ("econ", "indomain_roberta_large", "hip_bertscore"),
        ("econ", "indomain_roberta_large", "base_lora_only"),
        ("md", "indomain_roberta_large", "official_hip_r3"),
        ("md", "indomain_roberta_large", "base_lora_only"),
    ]
    coupling_out = []
    for bench, slot, sname in coupling_rows:
        recs = records[bench][sname]
        flagged = [r for r in recs if r["det"][slot]["orig_flag5"]]
        err_f = [r for r in flagged if not r["zfc"]]
        acc_f = [r for r in flagged if r["zfc"]]
        a = sum(1 for r in err_f if r["det"][slot]["pass5"])
        b = len(err_f) - a
        c = sum(1 for r in acc_f if r["det"][slot]["pass5"])
        d = len(acc_f) - c
        _, pval = fisher_exact([[a, b], [c, d]])
        p1 = a / len(err_f) if err_f else float("nan")
        p2 = c / len(acc_f) if acc_f else float("nan")
        rd = (p1 - p2) * 100.0
        # Newcombe score CI for risk difference using Wilson limits
        _, l1, u1 = wilson_ci(a, len(err_f))
        _, l2, u2 = wilson_ci(c, len(acc_f))
        l1, u1, l2, u2 = l1 / 100, u1 / 100, l2 / 100, u2 / 100
        rd_lo = ((p1 - p2) - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)) * 100.0
        rd_hi = ((p1 - p2) + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)) * 100.0
        # Haldane-Anscombe OR & 95% CI
        ah, bh, ch, dh = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        or_val = (ah * dh) / (bh * ch)
        se_log_or = math.sqrt(1 / ah + 1 / bh + 1 / ch + 1 / dh)
        or_lo = math.exp(math.log(or_val) - 1.95996 * se_log_or)
        or_hi = math.exp(math.log(or_val) + 1.95996 * se_log_or)
        coupling_out.append({
            "bench": bench,
            "detector": slot,
            "system": sname,
            "flag_n": len(flagged),
            "table_2x2_abcd": [a, b, c, d],
            "err_pass_pct": round(p1 * 100, 1),
            "acc_pass_pct": round(p2 * 100, 1),
            "rd_pp": round(rd, 1),
            "rd_ci95_pp": [round(rd_lo, 1), round(rd_hi, 1)],
            "haldane_or": round(or_val, 2),
            "haldane_or_ci95": [round(or_lo, 2), round(or_hi, 2)],
            "fisher_p": round(float(pval), 4),
        })

    return {"clustered_bootstrap": clustered_res, "coupling_effect_sizes": coupling_out}


def compute_retry_and_dev_cross() -> Dict[str, Any]:
    retry_out: Dict[str, Any] = {}
    for pref in ("econ", "md"):
        raw = json.loads((MD / f"results/raw_segment_cands/{pref}_v2_multidomain_twotier_seg_cands.json").read_text())
        extra = json.loads((AV / f"results/retry_cands/{pref}_extra_retry_cands.json").read_text())
        t3n = json.loads((EXP24 / f"three_tier/cache/{pref}_tier3_retry_needed.json").read_text())
        n_total = len(raw["flat_segs"])
        s1_lt2 = {i for i, row in enumerate(raw["cand_grid"]) if len(row) > 4}
        s12_zero = {int(k) for k in extra["extra_cands"].keys()}
        items = t3n.get("items", t3n) if isinstance(t3n, dict) else t3n
        s3_zero = {int(x["seg_idx"]) for x in items}
        # Exact total generated candidate counts per unit
        cand_counts = Counter()
        for i in range(n_total):
            c = len(raw["cand_grid"][i]) + len(extra["extra_cands"].get(str(i), [])) + (3 if i in s3_zero else 0)
            cand_counts[c] += 1
        any_retry = s1_lt2 | s12_zero | s3_zero
        retry_out[pref] = {
            "n_units": n_total,
            "stage1_lt2_retry": len(s1_lt2),
            "stage1_lt2_pct": round(len(s1_lt2) / n_total * 100, 2),
            "stage12_zero_retry": len(s12_zero),
            "stage12_zero_pct": round(len(s12_zero) / n_total * 100, 2),
            "stage3a_zero_retry": len(s3_zero),
            "stage3a_zero_pct": round(len(s3_zero) / n_total * 100, 2),
            "any_retry_units": len(any_retry),
            "any_retry_pct": round(len(any_retry) / n_total * 100, 2),
            "all_three_retries_overlap": len(s1_lt2 & s12_zero & s3_zero),
            "total_generated_cands_hist": dict(sorted(cand_counts.items())),
            "mean_cands_per_unit": round(sum(k * v for k, v in cand_counts.items()) / n_total, 2),
        }

    # Dev *_cross breakdown from verifier_training_summary.json
    vs = json.loads((AV / "results/verifier_training_summary.json").read_text())
    dev_by_cat = vs["best_finetuned_dev"]["by_category"]
    cross_negs = {k: v for k, v in dev_by_cat.items() if k.endswith("_cross")}
    same_negs = {k: v for k, v in dev_by_cat.items() if k.endswith("_same")}
    cross_n = sum(v["n"] for v in cross_negs.values())
    cross_ok = sum(round(v["n"] * v["acc_at_050"]) for v in cross_negs.values())
    same_n = sum(v["n"] for v in same_negs.values())
    same_ok = sum(round(v["n"] * v["acc_at_050"]) for v in same_negs.values())

    # 430-pair edit rates
    pert_rows = load_jsonl(EXP24 / "results/perturbation_430_pairs.jsonl")
    pert_r = defaultdict(list)
    for r in pert_rows:
        pert_r[r["category"]].append(compute_net_change_rate(r["source"], r["candidate"]))
    pert_stats = {
        cat: {
            "n": len(vals),
            "mean_R": round(float(np.mean(vals)), 4),
            "median_R": round(float(np.median(vals)), 4),
            "frac_ge_025": round(float(np.mean([v >= 0.25 for v in vals])), 4),
        }
        for cat, vals in pert_r.items()
    }

    return {
        "retry_funnel": retry_out,
        "dev_cross_vs_same_negatives": {
            "cross_total_n": cross_n,
            "cross_total_acc_pct": round(cross_ok / cross_n * 100, 2),
            "same_total_n": same_n,
            "same_total_acc_pct": round(same_ok / same_n * 100, 2),
            "cross_by_cat": cross_negs,
            "same_by_cat": same_negs,
        },
        "perturbation_430_edit_rates": pert_stats,
    }


def main() -> None:
    out = {
        "paper_overlap_and_licenses": compute_paper_overlap_and_licenses(),
        "human_vs_judge_2x2": compute_human_vs_judge_2x2(),
        **compute_clustered_bootstrap_and_coupling(),
        **compute_retry_and_dev_cross(),
    }
    out_path = EXP24 / "main" / "revision_tier1_stats.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path}")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
