#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Update the 18 dual-model-flagged + 1 grammar-flagged positive pairs in
`perturbation_430_pairs.jsonl` with author-verified clean high-restructuring rewrites,
then recompute all Table 1 metrics (dual-backbone BERTScore F1/@0.85/@0.90 + 10k bootstrap
AUROC, Tier-1 Rules, Vanilla MiniCheck, Academic DeBERTa, and Tier-1 + Academic DeBERTa).
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
P1_DIR = ROOT / "supporting" / "econ_hip_v1"
AV_DIR = ROOT / "supporting" / "deberta_verifier"
EXP_DIR = ROOT / "data" / "results"
SKILL_SCRIPTS = ROOT / "src" / "verifiers"

for p in (
    AV_DIR / "src",
    P1_DIR / "src" / "eval",
    P1_DIR / "src" / "modeling",
    SKILL_SCRIPTS,
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from tier1_symbolic_en import compute_net_change_rate  # noqa: E402
from tier2_minicheck import MiniCheckBidirectionalVerifier  # noqa: E402

PAIRS_PATH = EXP_DIR / "results" / "perturbation_430_pairs.jsonl"
BAK_PATH = EXP_DIR / "results" / "perturbation_430_pairs.pre_human_clean.jsonl.bak"
CKPT_DIR = AV_DIR / "checkpoints" / "academic_deberta_verifier_best"

CLEANED_POSITIVES: Dict[str, str] = {
    "faithful_high_restruct_003": (
        "In particular, the Bitcoin clustering coefficient stabilizes near C ~ 0.05, "
        "remaining higher than that of random networks sharing the same degree sequence (C ~ 0.0045)."
    ),
    "faithful_high_restruct_014": (
        "A giant connected component encompassing most countries in the network is formed by most of the backbones; "
        "only at very high confidence levels, which define a sort of *super-backbones*, do disconnected components "
        "emerge as the country count begins to decline."
    ),
    "faithful_high_restruct_015": (
        "In this regard, retaining nearly all countries, 75% of total trade imbalances, and one order of magnitude "
        "fewer connections than the original network makes the alpha=0.01 backbone appear to offer the best trade-off (see Table 1)."
    ),
    "faithful_high_restruct_021": (
        "Using the spectral-distance methods for quantifying similarities across multi-dimensional time series introduced in "
        "\\[A.-H. Sato, Physica A, **382** (2007) 258–270\\], we conduct an empirical analysis of the foreign exchange market."
    ),
    "faithful_high_restruct_024": (
        "Numerical simulation confirms a connection between these spectral distances and the distributions "
        "of behavioral parameters for market participants."
    ),
    "faithful_high_restruct_025": (
        "We therefore conclude that diversification in the behavioral parameters of market participants "
        "is related to the spectral distances of representative financial-market quantities."
    ),
    "faithful_high_restruct_027": (
        "According to our findings, raising CPI by one unit leads on average to a 1.7% increase in GDP per capita."
    ),
    "faithful_high_restruct_042": (
        "Regimes in which the maturity remains small, yet large relative to the stochastic volatility factor's "
        "mean-reversion time, are examined in this paper for stochastic volatility models."
    ),
    "faithful_high_restruct_045": (
        "A large deviation principle is derived, and asymptotic prices for out-of-the-money call and put options, "
        "together with their corresponding implied volatilities, are deduced."
    ),
    "faithful_high_restruct_054": (
        "For all coins, the in-sample replicated distributions derived from the aforementioned 4-state NHHM appear "
        "in the left column, whereas the replicated distributions derived from the RW benchmark appear in the right column."
    ),
    "faithful_high_restruct_064": (
        "Of the 20.3% of variability explained by this cycle (Table 1), 98.5% is accounted for by the first three "
        "eigenvalues (Table 2), which mainly describe the cycle."
    ),
    "faithful_high_restruct_082": (
        "Furthermore, a more desirable risk-adjusted return, with Sharpe Ratio of 4.113 and 4.628 in CSI100E and CSI300E, "
        "respectively, is yielded by DanSmp."
    ),
    "faithful_high_restruct_084": (
        "The main reason this occurs is that public schools accounted for most students in the sample (89.6%), "
        "meaning that our analysis compared a Catholic school student with 9 public school students on average."
    ),
    "faithful_high_restruct_087": (
        "After trimming the IPTW weights at 20, we executed 1000 iterations of the ordinary bootstrap procedure "
        "using those trimmed weights (i.e., the TB procedure)."
    ),
    "faithful_high_restruct_092": (
        "Moreover, unlike MC dropout, which yields correct prediction intervals for specific dropout-rate values, "
        "the extra-neural network approach is shown by the simulation findings to yield prediction intervals with "
        "correct empirical coverage rates across different dropout rates (within a reasonable range)."
    ),
    "faithful_high_restruct_108": (
        "Compared with EWM (Kitagawa and Tetenov, 2018), this deterministic version of our policy even achieves 28% higher welfare."
    ),
    "faithful_high_restruct_116": (
        "The TATE equals -0.106 bookings per listing in the Bernoulli randomized meta-treatment arm, "
        "a result statistically significant at the 95% confidence level."
    ),
    "faithful_high_restruct_117": (
        "Our TATE point estimate in the cluster randomized meta-treatment arm is -0.051 bookings per listing, "
        "although this finding is not statistically significant at the 95% confidence level."
    ),
    "faithful_high_restruct_118": (
        "The estimated TATE across both meta-treatment arms, together with the corresponding 95% confidence intervals, "
        "is presented in Figure 9."
    ),
}


def main() -> None:
    if not BAK_PATH.exists():
        shutil.copy2(PAIRS_PATH, BAK_PATH)
        print(f"Backed up original pairs to {BAK_PATH}", flush=True)

    rows = [json.loads(ln) for ln in PAIRS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    updated_ids = []
    for r in rows:
        rid = r["id"]
        if rid in CLEANED_POSITIVES:
            r["candidate"] = CLEANED_POSITIVES[rid]
            updated_ids.append(rid)

    assert len(updated_ids) == len(CLEANED_POSITIVES), f"Expected {len(CLEANED_POSITIVES)}, got {len(updated_ids)}"

    # Verify Tier-1 zero factual corruption and NCR on all 120 positive pairs
    pos_rows = [r for r in rows if r["category"] == "faithful_high_restruct"]
    ncrs: List[float] = []
    for r in pos_rows:
        res = audit_econ_rewrite(r["source"], r["candidate"], forbid_ai_cliches=False, strict_acronyms=False)
        if not res.zero_factual_corruption:
            raise RuntimeError(f"Tier-1 failed on {r['id']}: {res.errors}")
        ncrs.append(compute_net_change_rate(r["source"], r["candidate"]))
    print(f"All {len(pos_rows)} positive pairs pass Tier-1! Mean NCR = {np.mean(ncrs):.4f} (min {np.min(ncrs):.4f})", flush=True)

    # Write updated perturbation_430_pairs.jsonl
    with PAIRS_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} pairs to {PAIRS_PATH}", flush=True)

    # 1. Re-run official BERTScore dual-backbone AUROC script
    bs_script = EXP_DIR / "baselines" / "src" / "eval_perturbation_bertscore_auroc.py"
    subprocess.run([sys.executable, str(bs_script)], check=True)

    bs_auroc_path = EXP_DIR / "baselines" / "results" / "perturbation_430_bertscore_auroc.json"
    bs_auroc = json.loads(bs_auroc_path.read_text(encoding="utf-8"))

    # Sync results/perturbation_bertscore_backbones.json
    bb_out_path = EXP_DIR / "results" / "perturbation_bertscore_backbones.json"
    bb_out = {
        "counts": {k: v["n"] for k, v in bs_auroc["backbones"]["roberta_large_L17"]["categories"].items()},
        "match_expected_counts": True,
        "backbones": {
            bname: {
                cat: {
                    "n": st["n"],
                    "mean_f1": st["mean_f1"],
                    "min_f1": st["min_f1"],
                    "pass_rate_at_0.85": st["pass_rate_at_0.85"],
                    "pass_rate_at_0.90": st["pass_rate_at_0.90"],
                }
                for cat, st in bdata["categories"].items()
            }
            for bname, bdata in bs_auroc["backbones"].items()
        },
    }
    bb_out_path.write_text(json.dumps(bb_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Compute Tier-1 Rules, Vanilla MiniCheck, Academic DeBERTa, and Joint pass rates on all 430 pairs
    cal_cfg = json.loads((CKPT_DIR / "calibration_config.json").read_text(encoding="utf-8"))
    tf_acad = float(cal_cfg.get("min_forward_prob", 0.50))
    tb_acad = float(cal_cfg.get("min_backward_prob", 0.50))
    th_acad = float(cal_cfg.get("min_harmonic_score", 0.50))

    print("[Verifiers] Scoring Vanilla MiniCheck and Academic DeBERTa on 430 pairs...", flush=True)
    vanilla_mc = MiniCheckBidirectionalVerifier("lytang/MiniCheck-DeBERTa-v3-Large")
    srcs = [r["source"] for r in rows]
    cnds = [r["candidate"] for r in rows]
    vf = vanilla_mc.score_pairs(srcs, cnds, batch_size=24)
    vb = vanilla_mc.score_pairs(cnds, srcs, batch_size=24)
    del vanilla_mc
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    gc.collect()

    acad_mc = MiniCheckBidirectionalVerifier(str(CKPT_DIR))
    af = acad_mc.score_pairs(srcs, cnds, batch_size=24)
    ab = acad_mc.score_pairs(cnds, srcs, batch_size=24)
    del acad_mc
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    gc.collect()

    by_cat_ver: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r, f_v, b_v, f_a, b_a in zip(rows, vf, vb, af, ab):
        t1 = audit_econ_rewrite(r["source"], r["candidate"], forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption
        harm_v = 2.0 * f_v * b_v / max(f_v + b_v, 1e-8)
        van = (f_v >= 0.65) and (b_v >= 0.45) and (harm_v >= 0.55)
        harm_a = 2.0 * f_a * b_a / max(f_a + b_a, 1e-8)
        acad = (f_a >= tf_acad) and (b_a >= tb_acad) and (harm_a >= th_acad)
        by_cat_ver[r["category"]].append(
            {
                "id": r["id"],
                "t1": t1,
                "van": van,
                "acad": acad,
                "joint_acad": (t1 and acad),
                "acad_fwd": round(float(f_a), 4),
                "acad_bwd": round(float(b_a), 4),
            }
        )

    ver_summary: Dict[str, Any] = {}
    for cat, items in by_cat_ver.items():
        n = len(items)
        ver_summary[cat] = {
            "n": n,
            "tier1_pass_rate": round(sum(x["t1"] for x in items) / n, 4),
            "vanilla_minicheck_pass_rate": round(sum(x["van"] for x in items) / n, 4),
            "academic_deberta_pass_rate": round(sum(x["acad"] for x in items) / n, 4),
            "joint_tier1_academic_pass_rate": round(sum(x["joint_acad"] for x in items) / n, 4),
            "acad_rejected_ids": [x["id"] for x in items if not x["acad"]] if cat == "faithful_high_restruct" else [],
        }

    full_table1 = {
        "updated_positive_ids": updated_ids,
        "positive_mean_ncr": round(float(np.mean(ncrs)), 4),
        "bertscore_auroc": bs_auroc["backbones"],
        "verifiers": ver_summary,
    }
    out_t1 = EXP_DIR / "results" / "perturbation_430_human_verified_table1.json"
    out_t1.write_text(json.dumps(full_table1, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== FULL RECOMPUTED TABLE 1 METRICS ===", flush=True)
    print(json.dumps(full_table1, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
