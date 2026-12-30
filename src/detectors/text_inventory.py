#!/usr/bin/env python3
"""Unified text inventory and system registry for the ACL 2027 detector panel."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
W = ROOT / "work"
V1 = W / "261117-英文经管HIP微调与双层解码"
MD = W / "261117-跨学科定量实证语料扩充与微调"
AV = W / "261117-学术版DeBERTa核查模型微调与实测"
GT = W / "261119-原生模型前置句级筛选探针"
EXP24 = W / "261124-ACL2027保真改写论文补实验"
DET_DIR = EXP24 / "detectors"
CACHE_DIR = DET_DIR / "results" / "score_cache"
BASELINES_GEN_DIR = EXP24 / "baselines" / "generations"
THREE_TIER_GEN_DIR = EXP24 / "three_tier" / "generations"


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def get_system_registry() -> Dict[str, Dict[str, Path]]:
    """Return ordered mapping of benchmark -> {system_name: jsonl_path}, including any baseline generations."""
    g1 = V1 / "results" / "generations"
    g2 = MD / "results" / "generations"
    g3 = AV / "results" / "generations"

    econ: Dict[str, Path] = {
        "official_hip_r1": g1 / "official_hip_r1.jsonl",
        "official_hip_r3": g1 / "official_hip_r3.jsonl",
        "official_hip_r5": g1 / "official_hip_r5.jsonl",
        "bertscore_bo4_hip": g1 / "depo_bertscore_soft.jsonl",
        "v1_mixed_ablation_sft": g1 / "ours_mixed_ablation_sft.jsonl",
        "v1_econ_sft_only": g1 / "ours_econ_sft_only.jsonl",
        "v1_econ_sft_tier1": g1 / "ours_econ_sft_tier1.jsonl",
        "v1_econ_twotier_minicheck": g1 / "ours_full_twotier.jsonl",
        "v2_md_sft_only": g2 / "econ_v2_multidomain_sft_only.jsonl",
        "v2_md_twotier_minicheck": g2 / "econ_v2_multidomain_twotier.jsonl",
        "v2_acad_verifier_same_pool": g3 / "econ_v2_acad_verifier_same_pool.jsonl",
        "v2_acad_verifier_targeted_retry": g3 / "econ_v2_acad_verifier_targeted_retry.jsonl",
        "gating_G4_dual_seg_p50_greedy": GT / "main" / "sim_decoupled" / "econ_G4_dual_seg_p50_greedy.jsonl",
        "gating_G11_hip_twostage_greedy": GT / "main" / "sim_decoupled" / "econ_G11_hip_twostage_greedy.jsonl",
        "gating_R_rand_match_s1": DET_DIR / "results" / "gating_controls" / "econ_R_rand_match_s1.jsonl",
        "gating_R_rand_match_s2": DET_DIR / "results" / "gating_controls" / "econ_R_rand_match_s2.jsonl",
    }
    md: Dict[str, Path] = {
        "official_hip_r3": g2 / "md_official_hip_r3.jsonl",
        "v1_econ_twotier_minicheck": g2 / "md_v1_econ_twotier.jsonl",
        "v2_md_sft_only": g2 / "md_v2_multidomain_sft_only.jsonl",
        "v2_md_twotier_minicheck": g2 / "md_v2_multidomain_twotier.jsonl",
        "v2_acad_verifier_same_pool": g3 / "md_v2_acad_verifier_same_pool.jsonl",
        "v2_acad_verifier_targeted_retry": g3 / "md_v2_acad_verifier_targeted_retry.jsonl",
        "gating_G4_dual_seg_p50_greedy": GT / "main" / "sim_decoupled" / "md_G4_dual_seg_p50_greedy.jsonl",
        "gating_G11_hip_twostage_greedy": GT / "main" / "sim_decoupled" / "md_G11_hip_twostage_greedy.jsonl",
        "gating_R_rand_match_s1": DET_DIR / "results" / "gating_controls" / "md_R_rand_match_s1.jsonl",
        "gating_R_rand_match_s2": DET_DIR / "results" / "gating_controls" / "md_R_rand_match_s2.jsonl",
    }

    if THREE_TIER_GEN_DIR.exists():
        for p in sorted(THREE_TIER_GEN_DIR.glob("*.jsonl")):
            stem = p.stem
            if stem.startswith("twosided_human_"):
                continue
            if stem.startswith("econ_"):
                econ[stem[len("econ_") :]] = p
            elif stem.startswith("md_"):
                md[stem[len("md_") :]] = p

    if BASELINES_GEN_DIR.exists():
        for p in sorted(BASELINES_GEN_DIR.glob("*.jsonl")):
            stem = p.stem
            if stem.startswith("twosided_human_"):
                continue
            if stem.startswith("econ_"):
                econ[f"baseline_{stem[len('econ_'):]}"] = p
            elif stem.startswith("md_"):
                md[f"baseline_{stem[len('md_'):]}"] = p

    return {"econ_225": econ, "multidomain_240": md}


def get_twosided_human_registry() -> Dict[str, Dict[str, Path]]:
    """Return mapping of benchmark -> {system_name: jsonl_path} for two-sided human-rewrite controls."""
    econ: Dict[str, Path] = {}
    md: Dict[str, Path] = {}
    search_dirs = [DET_DIR / "results", BASELINES_GEN_DIR, THREE_TIER_GEN_DIR]
    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("twosided_human_*.jsonl")):
            stem = p.stem
            if stem.startswith("twosided_human_econ_"):
                econ[stem[len("twosided_human_econ_") :]] = p
            elif stem.startswith("twosided_human_md_"):
                md[stem[len("twosided_human_md_") :]] = p
    return {"econ_225": econ, "multidomain_240": md}


def collect_all_texts(include_baselines: bool = True) -> Dict[str, str]:
    """Collect sha1 -> text for every paragraph required for sanity checks, calibration, and test evaluation."""
    texts: Dict[str, str] = {}

    def add(t: Any) -> None:
        if isinstance(t, str) and t != "":
            texts.setdefault(sha1_text(t), t)

    # 1. RAID paired abstracts sanity set
    for r in load_jsonl(V1 / "data" / "raid_abstracts_paired_200.jsonl"):
        add(r.get("text"))

    # 2. Dev human calibration sets
    for r in load_jsonl(V1 / "data" / "raw_dev_sources_140.jsonl"):
        add(r.get("human_text"))
    for r in load_jsonl(MD / "data" / "raw_dev_multidomain.jsonl"):
        add(r.get("human_text"))

    # 3. Dev paired set
    for r in load_jsonl(MD / "data" / "dev_quant_multidomain_en.jsonl"):
        add(r.get("target_text"))
        add(r.get("source_text"))

    # 4. Test human & raw AI drafts
    for r in load_jsonl(V1 / "data" / "frozen_test_en.jsonl"):
        add(r.get("human_text"))
        add(r.get("ai_h2l_text"))
        add(r.get("ai_gen_text"))
    for r in load_jsonl(MD / "data" / "test_quant_multidomain_en.jsonl"):
        add(r.get("human_text"))
        add(r.get("ai_h2l_text"))
        add(r.get("ai_gen_text"))

    # 5. All system generations (both input_text and output_text)
    reg = get_system_registry()
    for bench_systems in reg.values():
        for name, path in bench_systems.items():
            if not include_baselines and name.startswith("baseline_"):
                continue
            if not path.exists():
                continue
            for r in load_jsonl(path):
                add(r.get("input_text"))
                add(r.get("output_text"))

    # 6. Two-sided human-rewrite controls
    for bench_humans in get_twosided_human_registry().values():
        for path in bench_humans.values():
            if not path.exists():
                continue
            for r in load_jsonl(path):
                add(r.get("input_text"))
                add(r.get("output_text"))

    return texts


def load_score_cache(slot: str, default_model_id: str, default_family: str) -> Dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"det_{slot}.json"
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        data.setdefault("slot", slot)
        data.setdefault("model_id", default_model_id)
        data.setdefault("family", default_family)
        data.setdefault("scores", {})
        return data
    return {
        "slot": slot,
        "model_id": default_model_id,
        "family": default_family,
        "scores": {},
    }


def save_score_cache(slot: str, data: Dict[str, Any]) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"det_{slot}.json"
    tmp = CACHE_DIR / f"det_{slot}.json.tmp"
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)
    return p


if __name__ == "__main__":
    inv = collect_all_texts()
    reg = get_system_registry()
    print(f"Total unique texts: {len(inv)}")
    for b, syss in reg.items():
        print(f"  {b}: {len(syss)} systems")
        for n, p in syss.items():
            print(f"    - {n}: {p.exists()} ({p.name})")
