#!/usr/bin/env python3
"""Unified evaluation metrics for the ACL 2027 local open-source detector panel.

For every detector in the panel, every benchmark (econ_225, multidomain_240), every subset
(all, H2L, G; plus per-discipline for multidomain_240), and every system (including raw AI
and all baselines):
- AUROC (test human vs system output) with bootstrap 95% CI
- TPR at dev-human-calibrated 1% FPR and 5% FPR thresholds, with bootstrap 95% CI
- Empirical FPR of those dev-calibrated thresholds on test human texts, with bootstrap 95% CI
- Among paragraphs flagged positive on original AI (at 1% and 5% FPR):
    * flip rate (output <= tau) with bootstrap 95% CI
    * faithful-and-flip rate (output <= tau AND zero_factual_corruption) with bootstrap 95% CI
    * share of flips corrupted
    * 2x2 corruption-vs-flip Fisher exact p-value
- Overall zero-factual-corruption rate (src/verifiers/check_econ_rewrite_en.py
  audit_econ_rewrite(src, out, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption)
  with bootstrap 95% CI
- Sanity check metrics on raid_abstracts_paired_200.jsonl and dev_quant_multidomain_en.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from text_inventory import (  # noqa: E402
    CACHE_DIR,
    DET_DIR,
    MD,
    ROOT,
    V1,
    get_system_registry,
    get_twosided_human_registry,
    load_jsonl,
    sha1_text,
)

sys.path.insert(0, str(ROOT / "src" / "verifiers"))
sys.path.insert(0, str(V1 / "src" / "modeling"))
from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from tier1_symbolic_en import compute_net_change_rate  # noqa: E402

PANEL_SLOTS = (
    "binoculars",
    "fast_detectgpt_falcon",
    "indomain_roberta_large",
    "adaptive_roberta_large",
    "indep_roberta_large",
    "desklib_academic",
    "radar_vicuna",
    "fast_detectgpt",
)

PRIMARY_SLOTS = (
    "binoculars",
    "fast_detectgpt_falcon",
    "indomain_roberta_large",
    "desklib_academic",
    "radar_vicuna",
)


def compute_auroc(human: np.ndarray, ai: np.ndarray) -> float:
    if human.size == 0 or ai.size == 0:
        return float("nan")
    diff = ai[:, None] - human[None, :]
    return float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / (ai.size * human.size))


def bootstrap_auroc(
    human: np.ndarray, ai: np.ndarray, n_boot: int = 2000, seed: int = 20261124
) -> Dict[str, Optional[float]]:
    if human.size == 0 or ai.size == 0:
        return {"point": None, "ci_low": None, "ci_high": None}
    point = compute_auroc(human, ai)
    rng = np.random.default_rng(seed)
    nh, na = human.size, ai.size
    # Vectorized in chunks to stay light on memory
    vals = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        hb = human[rng.integers(0, nh, size=nh)]
        ab = ai[rng.integers(0, na, size=na)]
        vals[i] = compute_auroc(hb, ab)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"point": round(point, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}


def bootstrap_prop(
    binary: np.ndarray, n_boot: int = 2000, seed: int = 20261124
) -> Dict[str, Any]:
    n = int(binary.size)
    if n == 0:
        return {"n": 0, "k": 0, "point": None, "ci_low": None, "ci_high": None}
    arr = binary.astype(np.float64)
    k = int(np.sum(arr))
    point = float(k / n)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": n,
        "k": k,
        "point": round(point, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }


def fisher_p(a: int, b: int, c: int, d: int) -> Optional[float]:
    try:
        from scipy.stats import fisher_exact

        return round(float(fisher_exact([[a, b], [c, d]])[1]), 5)
    except Exception:
        return None


def load_all_caches() -> Dict[str, Dict[str, Any]]:
    caches: Dict[str, Dict[str, Any]] = {}
    for slot in PANEL_SLOTS:
        p = CACHE_DIR / f"det_{slot}.json"
        if p.exists():
            caches[slot] = json.loads(p.read_text(encoding="utf-8"))
    return caches


def audit_zfc_cached(src: str, out: str, memo: Dict[Tuple[str, str], bool]) -> bool:
    key = (sha1_text(src), sha1_text(out))
    if key not in memo:
        memo[key] = bool(
            audit_econ_rewrite(
                src, out, forbid_ai_cliches=False, strict_acronyms=False
            ).zero_factual_corruption
        )
    return memo[key]


def evaluate_sanity(caches: Dict[str, Dict[str, Any]], n_boot: int) -> Dict[str, Any]:
    raid_rows = load_jsonl(V1 / "data" / "raid_abstracts_paired_200.jsonl")
    dev_rows = load_jsonl(MD / "data" / "dev_quant_multidomain_en.jsonl")
    out: Dict[str, Any] = {"raid_abstracts_200": {}, "dev_quant_multidomain_159": {}}

    for slot, c in caches.items():
        scores = c["scores"]
        rh = np.asarray([scores[sha1_text(r["text"])] for r in raid_rows if r["label"] == "human" and sha1_text(r["text"]) in scores], dtype=np.float64)
        ra = np.asarray([scores[sha1_text(r["text"])] for r in raid_rows if r["label"] != "human" and sha1_text(r["text"]) in scores], dtype=np.float64)
        if rh.size and ra.size:
            t1 = float(np.quantile(rh, 0.99))
            t5 = float(np.quantile(rh, 0.95))
            out["raid_abstracts_200"][slot] = {
                "n_human": int(rh.size),
                "n_ai": int(ra.size),
                "auroc": bootstrap_auroc(rh, ra, n_boot=n_boot),
                "tpr_at_1pct_fpr": bootstrap_prop(ra > t1, n_boot=n_boot),
                "tpr_at_5pct_fpr": bootstrap_prop(ra > t5, n_boot=n_boot),
                "human_mean": round(float(rh.mean()), 4),
                "ai_mean": round(float(ra.mean()), 4),
            }

        dh = np.asarray([scores[sha1_text(r["target_text"])] for r in dev_rows if sha1_text(r["target_text"]) in scores], dtype=np.float64)
        da = np.asarray([scores[sha1_text(r["source_text"])] for r in dev_rows if sha1_text(r["source_text"]) in scores], dtype=np.float64)
        if dh.size and da.size:
            t1 = float(np.quantile(dh, 0.99))
            t5 = float(np.quantile(dh, 0.95))
            out["dev_quant_multidomain_159"][slot] = {
                "n_human": int(dh.size),
                "n_ai": int(da.size),
                "auroc": bootstrap_auroc(dh, da, n_boot=n_boot),
                "tpr_at_1pct_fpr": bootstrap_prop(da > t1, n_boot=n_boot),
                "tpr_at_5pct_fpr": bootstrap_prop(da > t5, n_boot=n_boot),
                "human_mean": round(float(dh.mean()), 4),
                "ai_mean": round(float(da.mean()), 4),
            }
    return out


def build_raw_ai_records(bench: str, systems: Dict[str, Path]) -> List[Dict[str, Any]]:
    """Use the canonical input_text / subset / discipline list from the frozen targeted_retry file."""
    ref_path = systems.get("v2_acad_verifier_targeted_retry")
    if ref_path is None or not ref_path.exists():
        ref_path = next(p for p in systems.values() if p.exists())
    rows = load_jsonl(ref_path)
    return [
        {
            "eval_id": r["eval_id"],
            "subset": r.get("subset", "?"),
            "discipline": r.get("discipline", "econ_fin" if bench == "econ_225" else "?"),
            "input_text": r["input_text"],
            "output_text": r["input_text"],
            "is_raw_ai": True,
        }
        for r in rows
    ]


def evaluate_benchmark(
    bench: str,
    systems: Dict[str, Path],
    dev_h_texts: List[str],
    test_h_texts: List[str],
    caches: Dict[str, Dict[str, Any]],
    zfc_memo: Dict[Tuple[str, str], bool],
    n_boot: int,
) -> Dict[str, Any]:
    active_slots = [s for s in PANEL_SLOTS if s in caches]
    calibration: Dict[str, Any] = {}
    test_h_scores: Dict[str, np.ndarray] = {}

    for slot in active_slots:
        sc = caches[slot]["scores"]
        dh = np.asarray([sc[sha1_text(t)] for t in dev_h_texts if sha1_text(t) in sc], dtype=np.float64)
        th = np.asarray([sc[sha1_text(t)] for t in test_h_texts if sha1_text(t) in sc], dtype=np.float64)
        tau_1 = float(np.quantile(dh, 0.99))
        tau_5 = float(np.quantile(dh, 0.95))
        test_h_scores[slot] = th
        calibration[slot] = {
            "n_dev_human": int(dh.size),
            "n_test_human": int(th.size),
            "dev_human_mean": round(float(dh.mean()), 4),
            "dev_human_std": round(float(dh.std()), 4),
            "test_human_mean": round(float(th.mean()), 4),
            "test_human_std": round(float(th.std()), 4),
            "tau_1pct_fpr": round(tau_1, 6),
            "tau_5pct_fpr": round(tau_5, 6),
            "test_human_fpr_at_1pct_tau": bootstrap_prop(th > tau_1, n_boot=n_boot),
            "test_human_fpr_at_5pct_tau": bootstrap_prop(th > tau_5, n_boot=n_boot),
        }

    # Build system list starting with raw_ai_orig
    all_sys_rows: Dict[str, List[Dict[str, Any]]] = {"raw_ai_orig": build_raw_ai_records(bench, systems)}
    for name, path in systems.items():
        if path.exists():
            all_sys_rows[name] = load_jsonl(path)

    sys_results: Dict[str, Any] = {}
    subsets = ["all", "H2L", "G"]
    if bench == "multidomain_240":
        subsets.extend(["disc:econ_fin", "disc:cs_ai", "disc:biomed_clin", "disc:stat_eng"])

    for sys_name, rows in all_sys_rows.items():
        is_raw = sys_name == "raw_ai_orig"
        # Pre-audit ZFC once per row
        enriched = []
        for r in rows:
            src = r["input_text"]
            out = r["output_text"]
            zfc = True if is_raw else audit_zfc_cached(src, out, zfc_memo)
            enriched.append(
                {
                    "eval_id": r["eval_id"],
                    "subset": r.get("subset", "?"),
                    "discipline": r.get("discipline", "econ_fin" if bench == "econ_225" else "?"),
                    "src_sha": sha1_text(src),
                    "out_sha": sha1_text(out),
                    "zfc": zfc,
                }
            )

        sres: Dict[str, Any] = {"n_rows": len(rows), "subsets": {}}
        for sub in subsets:
            if sub == "all":
                sub_rows = enriched
            elif sub.startswith("disc:"):
                disc = sub.split(":", 1)[1]
                sub_rows = [x for x in enriched if x["discipline"] == disc]
            else:
                sub_rows = [x for x in enriched if x["subset"] == sub]
            if not sub_rows:
                continue

            zfc_arr = np.asarray([x["zfc"] for x in sub_rows], dtype=bool)
            sub_out: Dict[str, Any] = {
                "n": len(sub_rows),
                "zero_factual_corruption": bootstrap_prop(zfc_arr, n_boot=n_boot),
                "detectors": {},
            }

            for slot in active_slots:
                sc = caches[slot]["scores"]
                tau_1 = calibration[slot]["tau_1pct_fpr"]
                tau_5 = calibration[slot]["tau_5pct_fpr"]
                th = test_h_scores[slot]

                valid = [x for x in sub_rows if x["src_sha"] in sc and x["out_sha"] in sc]
                miss = len(sub_rows) - len(valid)
                if not valid:
                    sub_out["detectors"][slot] = {"n_scored": 0, "n_missing": miss}
                    continue

                orig_s = np.asarray([sc[x["src_sha"]] for x in valid], dtype=np.float64)
                out_s = np.asarray([sc[x["out_sha"]] for x in valid], dtype=np.float64)
                zfc_v = np.asarray([x["zfc"] for x in valid], dtype=bool)

                det_m: Dict[str, Any] = {
                    "n_scored": len(valid),
                    "n_missing": miss,
                    "out_mean": round(float(out_s.mean()), 4),
                    "out_std": round(float(out_s.std()), 4),
                    "auroc": bootstrap_auroc(th, out_s, n_boot=n_boot),
                    "tpr_at_1pct_fpr": bootstrap_prop(out_s > tau_1, n_boot=n_boot),
                    "tpr_at_5pct_fpr": bootstrap_prop(out_s > tau_5, n_boot=n_boot),
                }

                for fpr_tag, tau in (("1pct", tau_1), ("5pct", tau_5)):
                    flagged_mask = orig_s > tau
                    n_flag = int(np.sum(flagged_mask))
                    flip_arr = out_s[flagged_mask] <= tau
                    zfc_flag = zfc_v[flagged_mask]
                    faithful_flip_arr = flip_arr & zfc_flag

                    # 2x2 table among flagged: rows = corrupted vs faithful, cols = flipped vs not flipped
                    a = int(np.sum((~zfc_flag) & flip_arr))
                    b = int(np.sum((~zfc_flag) & (~flip_arr)))
                    c = int(np.sum(zfc_flag & flip_arr))
                    d = int(np.sum(zfc_flag & (~flip_arr)))
                    n_flip = a + c

                    det_m[f"cond_at_{fpr_tag}_fpr"] = {
                        "n_orig_flagged": n_flag,
                        "orig_tpr": round(n_flag / len(valid), 4),
                        "flip_rate": bootstrap_prop(flip_arr, n_boot=n_boot),
                        "faithful_flip_rate": bootstrap_prop(faithful_flip_arr, n_boot=n_boot),
                        "share_of_flips_corrupted": round(a / n_flip, 4) if n_flip > 0 else None,
                        "flip_rate_if_corrupted": round(a / (a + b), 4) if (a + b) > 0 else None,
                        "flip_rate_if_faithful": round(c / (c + d), 4) if (c + d) > 0 else None,
                        "fisher_p": fisher_p(a, b, c, d) if (not is_raw and n_flag > 0 and (a + b) > 0 and (c + d) > 0) else None,
                    }

                sub_out["detectors"][slot] = det_m

            # Also report joint panel coverage on the 3 new strong detectors (binoculars + fdg_falcon + indomain_roberta)
            strong_slots = [s for s in ("binoculars", "fast_detectgpt_falcon", "indomain_roberta_large") if s in active_slots]
            if len(strong_slots) == 3:
                valid = [
                    x
                    for x in sub_rows
                    if all(x["src_sha"] in caches[s]["scores"] and x["out_sha"] in caches[s]["scores"] for s in strong_slots)
                ]
                if valid:
                    for fpr_tag, tau_k in (("1pct", "tau_1pct_fpr"), ("5pct", "tau_5pct_fpr")):
                        orig_any = np.asarray(
                            [any(caches[s]["scores"][x["src_sha"]] > calibration[s][tau_k] for s in strong_slots) for x in valid],
                            dtype=bool,
                        )
                        out_pass_all = np.asarray(
                            [all(caches[s]["scores"][x["out_sha"]] <= calibration[s][tau_k] for s in strong_slots) for x in valid],
                            dtype=bool,
                        )
                        zfc_v = np.asarray([x["zfc"] for x in valid], dtype=bool)
                        flips = out_pass_all[orig_any]
                        fflips = flips & zfc_v[orig_any]
                        sub_out[f"joint_strong3_at_{fpr_tag}_fpr"] = {
                            "n_orig_flagged_any": int(np.sum(orig_any)),
                            "orig_flagged_any_rate": round(float(np.mean(orig_any)), 4),
                            "flip_all3_among_flagged": bootstrap_prop(flips, n_boot=n_boot),
                            "faithful_flip_all3_among_flagged": bootstrap_prop(fflips, n_boot=n_boot),
                        }

            sres["subsets"][sub] = sub_out
        sys_results[sys_name] = sres

    return {
        "benchmark": bench,
        "calibration_dev_human": calibration,
        "systems": sys_results,
    }


def evaluate_twosided_human(
    bench: str,
    human_systems: Dict[str, Path],
    calibration: Dict[str, Any],
    test_h_texts: List[str],
    caches: Dict[str, Dict[str, Any]],
    zfc_memo: Dict[Tuple[str, str], bool],
    n_boot: int,
) -> Dict[str, Any]:
    """Evaluate two-sided human-rewrite controls (Shill & Nandi 2026):
    empirical FPR on rewritten human texts at dev-human calibrated 1% and 5% FPR thresholds,
    plus v2.1 ZFC and lexical net change rate.
    """
    active_slots = [s for s in PANEL_SLOTS if s in caches]
    out: Dict[str, Any] = {}
    for sys_name, path in human_systems.items():
        if not path.exists():
            continue
        rows = load_jsonl(path)
        zfc_flags = [audit_zfc_cached(r["input_text"], r["output_text"], zfc_memo) for r in rows]
        ncrs = [compute_net_change_rate(r["input_text"], r["output_text"]) for r in rows]
        sys_out: Dict[str, Any] = {
            "n_rows": len(rows),
            "zero_factual_corruption": bootstrap_prop(np.asarray(zfc_flags, dtype=bool), n_boot=n_boot),
            "mean_net_change_rate": round(float(np.mean(ncrs)), 4) if ncrs else None,
            "detectors": {},
        }
        for slot in active_slots:
            sc = caches[slot]["scores"]
            tau_1 = calibration[slot]["tau_1pct_fpr"]
            tau_5 = calibration[slot]["tau_5pct_fpr"]
            th = np.asarray([sc[sha1_text(t)] for t in test_h_texts if sha1_text(t) in sc], dtype=np.float64)
            valid = [r for r in rows if sha1_text(r["output_text"]) in sc]
            miss = len(rows) - len(valid)
            if not valid:
                sys_out["detectors"][slot] = {"n_scored": 0, "n_missing": miss}
                continue
            out_s = np.asarray([sc[sha1_text(r["output_text"])] for r in valid], dtype=np.float64)
            sys_out["detectors"][slot] = {
                "n_scored": len(valid),
                "n_missing": miss,
                "out_mean": round(float(out_s.mean()), 4),
                "out_std": round(float(out_s.std()), 4),
                "auroc_vs_unrewritten_test_human": bootstrap_auroc(th, out_s, n_boot=n_boot),
                "emp_fpr_at_1pct_tau": bootstrap_prop(out_s > tau_1, n_boot=n_boot),
                "emp_fpr_at_5pct_tau": bootstrap_prop(out_s > tau_5, n_boot=n_boot),
            }
        out[sys_name] = sys_out
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument(
        "--out_path",
        default=str(DET_DIR / "results" / "panel_metrics_full.json"),
    )
    args = parser.parse_args()

    t0 = time.time()
    caches = load_all_caches()
    print(f"[eval] loaded caches: { {k: len(v['scores']) for k, v in caches.items()} }", flush=True)

    reg = get_system_registry()
    h_reg = get_twosided_human_registry()
    econ_dev_h = [r["human_text"] for r in load_jsonl(V1 / "data" / "raw_dev_sources_140.jsonl")]
    econ_test_h = [r["human_text"] for r in load_jsonl(V1 / "data" / "frozen_test_en.jsonl")]
    md_dev_h = [r["human_text"] for r in load_jsonl(MD / "data" / "raw_dev_multidomain.jsonl")]
    md_test_h = [r["human_text"] for r in load_jsonl(MD / "data" / "test_quant_multidomain_en.jsonl")]

    zfc_memo: Dict[Tuple[str, str], bool] = {}

    econ_bench = evaluate_benchmark(
        "econ_225", reg["econ_225"], econ_dev_h, econ_test_h, caches, zfc_memo, n_boot=args.n_boot
    )
    md_bench = evaluate_benchmark(
        "multidomain_240", reg["multidomain_240"], md_dev_h, md_test_h, caches, zfc_memo, n_boot=args.n_boot
    )

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_boot": args.n_boot,
        "bootstrap_seed": 20261124,
        "score_convention": "Higher score = more AI-like across all detectors (Binoculars stores -B(x)).",
        "fidelity_criterion": "src/verifiers/check_econ_rewrite_en.py audit_econ_rewrite(src, out, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption",
        "detectors_meta": {
            slot: {
                "model_id": caches[slot].get("model_id"),
                "family": caches[slot].get("family"),
                "n_cached": len(caches[slot].get("scores", {})),
            }
            for slot in PANEL_SLOTS
            if slot in caches
        },
        "sanity_checks": evaluate_sanity(caches, n_boot=args.n_boot),
        "benchmarks": {
            "econ_225": econ_bench,
            "multidomain_240": md_bench,
        },
        "twosided_human_controls": {
            "econ_225": evaluate_twosided_human(
                "econ_225", h_reg["econ_225"], econ_bench["calibration_dev_human"], econ_test_h, caches, zfc_memo, n_boot=args.n_boot
            ),
            "multidomain_240": evaluate_twosided_human(
                "multidomain_240", h_reg["multidomain_240"], md_bench["calibration_dev_human"], md_test_h, caches, zfc_memo, n_boot=args.n_boot
            ),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] wrote {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
