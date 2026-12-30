#!/usr/bin/env python3
"""Unified M4 Detector Scoring & Full-Panel Evaluation (non-destructive).

Scores ALL unique texts across the entire ACL 2027 benchmark inventory (~9,500 texts,
including all baselines, two-sided human controls, Stage 1+3 ablation, restructuring-depth
ablations, dev/calib, and RAID-200) using ONLY the three locally-trained M4 RoBERTa-Large
checkpoints (`indep_roberta_large_best`, `adaptive_roberta_large_best`,
`indomain_roberta_large_best`) + copies the 5 off-the-shelf pretrained caches (and fills
missing `stage1_plus_stage3` scores for `desklib_academic`).

Writes exclusively to `detectors/results/score_cache_m4/` and
`detectors/results/panel_metrics_full_m4.json` + `m4_unified_tables_report.json`
without touching legacy M5 Pro caches.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import shutil
import sys
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from text_inventory import (  # noqa: E402
    AV,
    CACHE_DIR as LEGACY_CACHE_DIR,
    DET_DIR,
    EXP24,
    MD,
    ROOT,
    V1,
    collect_all_texts,
    get_system_registry,
    get_twosided_human_registry,
    load_jsonl,
    sha1_text,
)
import eval_panel_metrics as epm  # noqa: E402

for p in (
    ROOT / "src" / "verifiers",
    V1 / "src" / "eval",
    EXP24 / "src",
    EXP24 / "baselines" / "src",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from compute_revision_stats import norm_paper_id  # noqa: E402
from detectors_en import DesklibAcademicDetector  # noqa: E402
from run_full465_gemini_judge import seed_existing_annotation_cache  # noqa: E402

M4_CACHE_DIR = DET_DIR / "results" / "score_cache_m4"
M4_PANEL_OUT = DET_DIR / "results" / "panel_metrics_full_m4.json"
M4_REPORT_OUT = DET_DIR / "results" / "m4_unified_tables_report.json"

M4_ROBERTA_SLOTS = {
    "indep_roberta_large": (
        DET_DIR / "checkpoints" / "indep_roberta_large_best",
        "roberta-large-independent-longcat25-1440pairs-m4",
    ),
    "adaptive_roberta_large": (
        DET_DIR / "checkpoints" / "adaptive_roberta_large_best",
        "roberta-large-adaptive-supervised-3521pairs+720rewrites-m4",
    ),
    "indomain_roberta_large": (
        DET_DIR / "checkpoints" / "indomain_roberta_large_best",
        "roberta-large-indomain-supervised-3521pairs-m4",
    ),
}

PRETRAINED_SLOTS = (
    "binoculars",
    "fast_detectgpt_falcon",
    "desklib_academic",
    "radar_vicuna",
    "fast_detectgpt",
)


def rhu(k: int, n: int) -> float:
    return float((Decimal(k * 100) / Decimal(max(n, 1))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def pair_sha1(s: str, r: str) -> str:
    return hashlib.sha1((s.strip() + "\n<SEP>\n" + r.strip()).encode("utf-8")).hexdigest()


def clear_mps() -> None:
    gc.collect()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def save_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


@torch.no_grad()
def score_roberta_slot(
    slot: str,
    ckpt_dir: Path,
    family: str,
    inventory: Dict[str, str],
    device: str,
    batch_size: int = 16,
    max_length: int = 512,
) -> Dict[str, Any]:
    out_p = M4_CACHE_DIR / f"det_{slot}.json"
    if out_p.exists():
        cache = json.loads(out_p.read_text(encoding="utf-8"))
        cache.setdefault("scores", {})
    else:
        cache = {
            "slot": slot,
            "model_id": str(ckpt_dir),
            "family": family,
            "hardware": "Apple M4 (24 GB, MPS bf16)",
            "scores": {},
        }

    todo = [(k, t) for k, t in inventory.items() if k not in cache["scores"]]
    print(f"[M4 score {slot}] inventory={len(inventory)} cached={len(cache['scores'])} todo={len(todo)}", flush=True)
    if not todo:
        return cache

    # Sort by text length to minimize padding waste (deterministic & ~2x faster on MPS)
    todo.sort(key=lambda kv: (len(kv[1]), kv[0]))

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True)
    mod = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir), local_files_only=True).to(device).eval()

    for start in range(0, len(todo), 1600):
        chunk = todo[start : start + 1600]
        for b0 in range(0, len(chunk), batch_size):
            batch = chunk[b0 : b0 + batch_size]
            keys = [k for k, _ in batch]
            txts = [t for _, t in batch]
            enc = tok(txts, truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(device)
            if device == "mps":
                with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                    logits = mod(**enc).logits
            else:
                logits = mod(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
            for k, p in zip(keys, probs):
                cache["scores"][k] = float(p)
        save_json_atomic(out_p, cache)
        clear_mps()
        done = min(start + 1600, len(todo))
        print(f"  [{slot}] {done}/{len(todo)} elapsed={time.time() - t0:.1f}s", flush=True)

    del mod, tok
    clear_mps()
    return cache


def prepare_pretrained_caches(inventory: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    M4_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    caches: Dict[str, Dict[str, Any]] = {}
    for slot in PRETRAINED_SLOTS:
        src = LEGACY_CACHE_DIR / f"det_{slot}.json"
        dst = M4_CACHE_DIR / f"det_{slot}.json"
        if not dst.exists() and src.exists():
            shutil.copy2(src, dst)
        if dst.exists():
            caches[slot] = json.loads(dst.read_text(encoding="utf-8"))

    # Fill any missing desklib_academic texts (e.g. stage1_plus_stage3)
    if "desklib_academic" in caches:
        sc = caches["desklib_academic"]["scores"]
        todo = [(k, t) for k, t in inventory.items() if k not in sc]
        if todo:
            print(f"[M4 score desklib_academic] filling {len(todo)} missing texts", flush=True)
            det = DesklibAcademicDetector(model_id="desklib/ai-text-detector-academic-v1.01")
            for st in range(0, len(todo), 200):
                sub = todo[st : st + 200]
                probs = det.score_texts([t for _, t in sub], batch_size=8)
                for (k, _), p in zip(sub, probs):
                    sc[k] = float(p)
            save_json_atomic(M4_CACHE_DIR / "det_desklib_academic.json", caches["desklib_academic"])
            del det
            clear_mps()
    return caches


def compute_extra_m4_reports(caches: Dict[str, Dict[str, Any]], panel: Dict[str, Any]) -> Dict[str, Any]:
    jcache = seed_existing_annotation_cache()
    for p in (
        EXP24 / "baselines/results/blind_judge/full465_gemini_4_neon_medium_cache.jsonl",
        EXP24 / "three_tier/cache/ablation_s1_s3/judge_cache_s1_s3.jsonl",
    ):
        if p.exists():
            for r in load_jsonl(p):
                if r.get("api_ok") and r.get("pair_sha1"):
                    jcache[r["pair_sha1"]] = r

    dev_h = {
        "econ": [r["human_text"] for r in load_jsonl(V1 / "data/raw_dev_sources_140.jsonl")],
        "md": [r["human_text"] for r in load_jsonl(MD / "data/raw_dev_multidomain.jsonl")],
    }
    econ_meta = {r["sample_id"]: norm_paper_id(r) for r in load_jsonl(V1 / "data/frozen_test_en.jsonl")}
    md_meta = {r["sample_id"]: norm_paper_id(r) for r in load_jsonl(MD / "data/test_quant_multidomain_en.jsonl")}

    def map_pid(eid: str, mp: Dict[str, str]) -> str:
        return mp[re.sub(r"_(H2L|G)$", "", eid)]

    sys_files = {
        "econ": {
            "official_hip_r3": V1 / "results/generations/official_hip_r3.jsonl",
            "hip_bertscore": V1 / "results/generations/depo_bertscore_soft.jsonl",
            "deepseek_prompt": EXP24 / "baselines/generations/econ_inst_deepseek_prompt.jsonl",
            "deepseek_rd": EXP24 / "baselines/generations/econ_inst_deepseek_twotier.jsonl",
            "ours_wo_critic": AV / "results/generations/econ_v2_acad_verifier_targeted_retry.jsonl",
            "ours_full": EXP24 / "three_tier/generations/econ_ours_three_tier.jsonl",
            "stage1_plus_stage3": EXP24 / "three_tier/generations/econ_stage1_plus_stage3.jsonl",
        },
        "md": {
            "official_hip_r3": MD / "results/generations/md_official_hip_r3.jsonl",
            "deepseek_prompt": EXP24 / "baselines/generations/md_inst_deepseek_prompt.jsonl",
            "deepseek_rd": EXP24 / "baselines/generations/md_inst_deepseek_twotier.jsonl",
            "ours_wo_critic": AV / "results/generations/md_v2_acad_verifier_targeted_retry.jsonl",
            "ours_full": EXP24 / "three_tier/generations/md_ours_three_tier.jsonl",
            "stage1_plus_stage3": EXP24 / "three_tier/generations/md_stage1_plus_stage3.jsonl",
        },
    }

    fp_out: Dict[str, Any] = {}
    fallback_dose: Dict[str, Any] = {}

    for b in ("econ", "md"):
        p_map = econ_meta if b == "econ" else md_meta
        fp_out[b] = {"systems": {}, "paired_diffs": {}, "clustered_p5_p1": {}}
        sys_vecs: Dict[str, Dict[str, Any]] = {}
        for s, p in sys_files[b].items():
            rows = load_jsonl(p)
            ik = "input_text" if "input_text" in rows[0] else "source_text"
            ok = "output_text" if "output_text" in rows[0] else "rewritten_text"
            pids = [map_pid(r["eval_id"], p_map) for r in rows]
            f_flags = [jcache[pair_sha1(r[ik], r[ok])]["FAITHFUL"] == "Y" for r in rows]
            z_flags = [audit_econ_rewrite(r[ik], r[ok], forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption for r in rows]

            fp_out[b]["systems"][s] = {}
            sys_vecs[s] = {"pids": pids}
            for slot in ("indep_roberta_large", "adaptive_roberta_large", "indomain_roberta_large", "desklib_academic"):
                sc = caches[slot]["scores"]
                tau5 = float(np.quantile([sc[sha1_text(t)] for t in dev_h[b]], 0.95))
                tau1 = float(np.quantile([sc[sha1_text(t)] for t in dev_h[b]], 0.99))
                fl5 = [i for i, r in enumerate(rows) if sc[sha1_text(r[ik])] > tau5]
                fl1 = [i for i, r in enumerate(rows) if sc[sha1_text(r[ik])] > tau1]
                inv5 = [1 if (sc[sha1_text(rows[i][ok])] <= tau5 and z_flags[i]) else 0 for i in fl5]
                inv1 = [1 if (sc[sha1_text(rows[i][ok])] <= tau1 and z_flags[i]) else 0 for i in fl1]
                fth5 = [1 if (sc[sha1_text(rows[i][ok])] <= tau5 and f_flags[i]) else 0 for i in fl5]
                fth1 = [1 if (sc[sha1_text(rows[i][ok])] <= tau1 and f_flags[i]) else 0 for i in fl1]
                fp_out[b]["systems"][s][slot] = {
                    "n_flagged_5": len(fl5),
                    "inv_pass5_k": sum(inv5),
                    "inv_pass5_pct": rhu(sum(inv5), len(fl5)),
                    "faith_pass5_k": sum(fth5),
                    "faith_pass5_pct": rhu(sum(fth5), len(fl5)),
                    "n_flagged_1": len(fl1),
                    "inv_pass1_k": sum(inv1),
                    "inv_pass1_pct": rhu(sum(inv1), len(fl1)),
                    "faith_pass1_k": sum(fth1),
                    "faith_pass1_pct": rhu(sum(fth1), len(fl1)),
                }
                sys_vecs[s][slot] = {"fl5": fl5, "inv5": inv5, "fth5": fth5, "fl1": fl1, "inv1": inv1}

        # 10k Paper-clustered CIs for Ours (Full), Ours w/o Critic, DeepSeek+R&D, Official HIP
        rng = np.random.default_rng(20261221)
        unique_pids = sorted(set(sys_vecs["ours_full"]["pids"]))
        pid_to_idx: Dict[str, List[int]] = {}
        for i, pid in enumerate(sys_vecs["ours_full"]["pids"]):
            pid_to_idx.setdefault(pid, []).append(i)
        n_cl = len(unique_pids)
        draws = rng.integers(0, n_cl, size=(10000, n_cl))

        for slot in ("indep_roberta_large", "adaptive_roberta_large", "indomain_roberta_large"):
            fl5 = sys_vecs["ours_full"][slot]["fl5"]
            fl5_set = set(fl5)
            pos5 = {idx: j for j, idx in enumerate(fl5)}
            cl_m5 = [[pos5[i] for i in pid_to_idx[pid] if i in fl5_set] for pid in unique_pids]
            cl_n5 = np.asarray([len(m) for m in cl_m5], dtype=np.float64)
            denom5 = cl_n5[draws].sum(axis=1)

            fl1 = sys_vecs["ours_full"][slot]["fl1"]
            fl1_set = set(fl1)
            pos1 = {idx: j for j, idx in enumerate(fl1)}
            cl_m1 = [[pos1[i] for i in pid_to_idx[pid] if i in fl1_set] for pid in unique_pids]
            cl_n1 = np.asarray([len(m) for m in cl_m1], dtype=np.float64)
            denom1 = cl_n1[draws].sum(axis=1)

            def cl_boot(vec: List[int], cl_m: List[List[int]], denom: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
                arr = np.asarray(vec, dtype=np.float64)
                cl_s = np.asarray([arr[m].sum() if m else 0.0 for m in cl_m], dtype=np.float64)
                rates = cl_s[draws].sum(axis=1) / denom * 100.0
                return round(float(arr.mean() * 100), 1), round(float(np.quantile(rates, 0.025)), 1), round(float(np.quantile(rates, 0.975)), 1), rates

            # Clustered CIs for P@5, P@1, F@5 on key systems
            fp_out[b]["clustered_p5_p1"][slot] = {}
            rates_f5: Dict[str, np.ndarray] = {}
            rates_p5: Dict[str, np.ndarray] = {}
            for s in ("official_hip_r3", "deepseek_rd", "ours_wo_critic", "ours_full"):
                p5_pt, p5_lo, p5_hi, r_p5 = cl_boot(sys_vecs[s][slot]["inv5"], cl_m5, denom5)
                p1_pt, p1_lo, p1_hi, _ = cl_boot(sys_vecs[s][slot]["inv1"], cl_m1, denom1)
                f5_pt, f5_lo, f5_hi, r_f5 = cl_boot(sys_vecs[s][slot]["fth5"], cl_m5, denom5)
                fp_out[b]["clustered_p5_p1"][slot][s] = {
                    "p5": [p5_pt, p5_lo, p5_hi],
                    "p1": [p1_pt, p1_lo, p1_hi],
                    "f5": [f5_pt, f5_lo, f5_hi],
                }
                rates_f5[s] = r_f5
                rates_p5[s] = r_p5

            d_f5_woc = rates_f5["ours_full"] - rates_f5["ours_wo_critic"]
            d_f5_ds = rates_f5["ours_full"] - rates_f5["deepseek_rd"]
            d_p5_ds = rates_p5["ours_full"] - rates_p5["deepseek_rd"]
            fp_out[b]["paired_diffs"][slot] = {
                "f5_full_minus_woc": [round(float((np.mean(sys_vecs["ours_full"][slot]["fth5"]) - np.mean(sys_vecs["ours_wo_critic"][slot]["fth5"])) * 100), 1), round(float(np.quantile(d_f5_woc, 0.025)), 1), round(float(np.quantile(d_f5_woc, 0.975)), 1)],
                "f5_full_minus_dsrd": [round(float((np.mean(sys_vecs["ours_full"][slot]["fth5"]) - np.mean(sys_vecs["deepseek_rd"][slot]["fth5"])) * 100), 1), round(float(np.quantile(d_f5_ds, 0.025)), 1), round(float(np.quantile(d_f5_ds, 0.975)), 1)],
                "p5_full_minus_dsrd": [round(float((np.mean(sys_vecs["ours_full"][slot]["inv5"]) - np.mean(sys_vecs["deepseek_rd"][slot]["inv5"])) * 100), 1), round(float(np.quantile(d_p5_ds, 0.025)), 1), round(float(np.quantile(d_p5_ds, 0.975)), 1)],
            }

        # Fallback dose-response on Domain RoBERTa (5% FPR) for Ours (Full)
        rows_full = load_jsonl(sys_files[b]["ours_full"])
        sc_dom = caches["indomain_roberta_large"]["scores"]
        tau5_dom = float(np.quantile([sc_dom[sha1_text(t)] for t in dev_h[b]], 0.95))
        bins: Dict[str, List[int]] = {"0": [], "1": [], ">=2": []}
        for r in rows_full:
            n_fb = int(r.get("n_fallback_units", r.get("fallback_units", 0)))
            flagged = 1 if sc_dom[sha1_text(r["output_text"])] > tau5_dom else 0
            key = "0" if n_fb == 0 else ("1" if n_fb == 1 else ">=2")
            bins[key].append(flagged)
        fallback_dose[b] = {
            k: {"n": len(v), "k_flagged": sum(v), "flag_rate_pct": rhu(sum(v), len(v))}
            for k, v in bins.items()
        }

    return {"faithful_pass_and_ci": fp_out, "fallback_dose_domain_5pct": fallback_dose}


def main() -> None:
    t0 = time.time()
    device = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
    inventory = collect_all_texts(include_baselines=True)
    print(f"[M4 unified] device={device} unique_texts={len(inventory)}", flush=True)

    caches = prepare_pretrained_caches(inventory)
    for slot, (ckpt_dir, fam) in M4_ROBERTA_SLOTS.items():
        caches[slot] = score_roberta_slot(slot, ckpt_dir, fam, inventory, device=device, batch_size=16, max_length=512)

    print("[M4 unified] running full panel evaluation (n_boot=2000)...", flush=True)
    reg = get_system_registry()
    h_reg = get_twosided_human_registry()
    econ_dev_h = [r["human_text"] for r in load_jsonl(V1 / "data" / "raw_dev_sources_140.jsonl")]
    econ_test_h = [r["human_text"] for r in load_jsonl(V1 / "data" / "frozen_test_en.jsonl")]
    md_dev_h = [r["human_text"] for r in load_jsonl(MD / "data" / "raw_dev_multidomain.jsonl")]
    md_test_h = [r["human_text"] for r in load_jsonl(MD / "data" / "test_quant_multidomain_en.jsonl")]

    zfc_memo: Dict[Tuple[str, str], bool] = {}
    econ_bench = epm.evaluate_benchmark("econ_225", reg["econ_225"], econ_dev_h, econ_test_h, caches, zfc_memo, n_boot=2000)
    md_bench = epm.evaluate_benchmark("multidomain_240", reg["multidomain_240"], md_dev_h, md_test_h, caches, zfc_memo, n_boot=2000)

    panel = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": "Apple M4 (24 GB, unified single-hardware M4 RoBERTa checkpoints)",
        "n_boot": 2000,
        "bootstrap_seed": 20261124,
        "detectors_meta": {
            slot: {
                "model_id": caches[slot].get("model_id"),
                "family": caches[slot].get("family"),
                "n_cached": len(caches[slot].get("scores", {})),
            }
            for slot in epm.PANEL_SLOTS
            if slot in caches
        },
        "sanity_checks": epm.evaluate_sanity(caches, n_boot=2000),
        "benchmarks": {
            "econ_225": econ_bench,
            "multidomain_240": md_bench,
        },
        "twosided_human_controls": {
            "econ_225": epm.evaluate_twosided_human(
                "econ_225", h_reg["econ_225"], econ_bench["calibration_dev_human"], econ_test_h, caches, zfc_memo, n_boot=2000
            ),
            "multidomain_240": epm.evaluate_twosided_human(
                "multidomain_240", h_reg["multidomain_240"], md_bench["calibration_dev_human"], md_test_h, caches, zfc_memo, n_boot=2000
            ),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    save_json_atomic(M4_PANEL_OUT, panel)
    print(f"[M4 unified] wrote {M4_PANEL_OUT}", flush=True)

    extra = compute_extra_m4_reports(caches, panel)
    save_json_atomic(M4_REPORT_OUT, extra)
    print(f"[M4 unified] wrote {M4_REPORT_OUT} | total_elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
