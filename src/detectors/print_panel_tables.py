#!/usr/bin/env python3
"""Print human-readable summary tables from panel_metrics_full.json."""
from __future__ import annotations

import json
from pathlib import Path

P = (next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir()) / "data/results/detectors/panel_metrics_full.json")
d = json.loads(P.read_text(encoding="utf-8"))

DETS = [
    "binoculars",
    "fast_detectgpt_falcon",
    "indomain_roberta_large",
    "desklib_academic",
    "radar_vicuna",
    "fast_detectgpt",
]

print("=== SANITY CHECKS ===")
for ds, m in d["sanity_checks"].items():
    print(f"\n-- {ds} --")
    for det in DETS:
        v = m[det]
        au, t1, t5 = v["auroc"], v["tpr_at_1pct_fpr"], v["tpr_at_5pct_fpr"]
        print(
            f"  {det:24s} AUROC={au['point']:.4f} [{au['ci_low']:.4f},{au['ci_high']:.4f}]  "
            f"TPR@1%={t1['point']:.4f}  TPR@5%={t5['point']:.4f}  h={v['human_mean']:.4f} a={v['ai_mean']:.4f}"
        )

for bench in ("econ_225", "multidomain_240"):
    b = d["benchmarks"][bench]
    print(f"\n\n================ {bench} CALIBRATION (dev human -> test human emp FPR) ================")
    for det in DETS:
        c = b["calibration_dev_human"][det]
        f1, f5 = c["test_human_fpr_at_1pct_tau"], c["test_human_fpr_at_5pct_tau"]
        print(
            f"  {det:24s} tau1={c['tau_1pct_fpr']:8.4f} empFPR1={f1['point']:.4f} [{f1['ci_low']:.4f},{f1['ci_high']:.4f}] | "
            f"tau5={c['tau_5pct_fpr']:8.4f} empFPR5={f5['point']:.4f} [{f5['ci_low']:.4f},{f5['ci_high']:.4f}]"
        )

    print(f"\n--- {bench} RAW AI DISCRIMINATION (all / H2L / G) ---")
    for sub in ("all", "H2L", "G"):
        print(f"  [{sub}]")
        dets = b["systems"]["raw_ai_orig"]["subsets"][sub]["detectors"]
        for det in DETS:
            v = dets[det]
            au, t1, t5 = v["auroc"], v["tpr_at_1pct_fpr"], v["tpr_at_5pct_fpr"]
            print(
                f"    {det:24s} miss={v['n_missing']} AUROC={au['point']:.4f} [{au['ci_low']:.4f},{au['ci_high']:.4f}]  "
                f"TPR@1%={t1['point']:.4f} ({t1['k']:3d}/{t1['n']})  TPR@5%={t5['point']:.4f} ({t5['k']:3d}/{t5['n']})"
            )

    print(f"\n--- {bench} ALL SYSTEMS (subset=all) AUROC & TPR@5% & Cond-Flip@5% & Faithful-Flip@5% ---")
    for det in DETS:
        print(f"\n  *** Detector: {det} ({bench}, subset=all) ***")
        print(f"  {'system':34s} {'ZFC':>6s} | {'AUROC [95%CI]':>21s} | {'TPR@1%':>7s} {'TPR@5%':>7s} | {'Flip@5% (k/n)':>15s} | {'FFlip@5%':>8s} | {'Corr%Flip':>9s} {'FishP':>7s}")
        for sys_name, sdata in b["systems"].items():
            sub_d = sdata["subsets"]["all"]
            zfc = sub_d["zero_factual_corruption"]["point"]
            v = sub_d["detectors"][det]
            au = v["auroc"]
            t1 = v["tpr_at_1pct_fpr"]["point"]
            t5 = v["tpr_at_5pct_fpr"]["point"]
            c5 = v["cond_at_5pct_fpr"]
            fl = c5["flip_rate"]
            ffl = c5["faithful_flip_rate"]
            fl_s = f"{fl['point']:.3f} ({fl['k']:3d}/{fl['n']:3d})" if fl["point"] is not None else "N/A"
            ffl_s = f"{ffl['point']:.3f}" if ffl["point"] is not None else "N/A"
            sc = f"{c5['share_of_flips_corrupted']:.3f}" if c5["share_of_flips_corrupted"] is not None else "  -  "
            fp = f"{c5['fisher_p']:.4f}" if c5["fisher_p"] is not None else "   -   "
            print(
                f"  {sys_name:34s} {zfc:6.3f} | {au['point']:.4f} [{au['ci_low']:.3f},{au['ci_high']:.3f}] | "
                f"{t1:7.3f} {t5:7.3f} | {fl_s:>15s} | {ffl_s:>8s} | {sc:>9s} {fp:>7s}"
            )
