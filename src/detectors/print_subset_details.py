#!/usr/bin/env python3
"""Print H2L/G subsets, 1% FPR conditional metrics, 4-discipline breakdown, and raw score means."""
from __future__ import annotations

import json
from pathlib import Path

P = (next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir()) / "data/results/detectors/panel_metrics_full.json")
d = json.loads(P.read_text(encoding="utf-8"))

KEY_SYS_ECON = [
    "raw_ai_orig",
    "official_hip_r1",
    "official_hip_r3",
    "official_hip_r5",
    "bertscore_bo4_hip",
    "baseline_inst_deepseek_prompt",
    "baseline_inst_gemini_prompt",
    "baseline_inst_longcat_prompt",
    "baseline_inst_deepseek_twotier",
    "v1_mixed_ablation_sft",
    "v1_econ_sft_only",
    "v2_md_sft_only",
    "v2_md_twotier_minicheck",
    "v2_acad_verifier_targeted_retry",
]
KEY_SYS_MD = [
    "raw_ai_orig",
    "official_hip_r3",
    "baseline_inst_deepseek_prompt",
    "baseline_inst_gemini_prompt",
    "baseline_inst_longcat_prompt",
    "baseline_inst_deepseek_twotier",
    "v1_econ_twotier_minicheck",
    "v2_md_sft_only",
    "v2_md_twotier_minicheck",
    "v2_acad_verifier_targeted_retry",
]

for bench, syss in (("econ_225", KEY_SYS_ECON), ("multidomain_240", KEY_SYS_MD)):
    b = d["benchmarks"][bench]
    for det in ("indomain_roberta_large", "desklib_academic", "binoculars"):
        for sub in ("all", "H2L", "G"):
            print(f"\n=== {bench} | {det} | subset={sub} ===")
            print(
                f"  {'system':34s} {'ZFC':>6s} | {'AUROC [95%CI]':>21s} | {'TPR@1%':>6s} {'TPR@5%':>6s} | "
                f"{'FFlip@1% (k/n)':>15s} | {'FFlip@5% (k/n)':>15s} | {'Flip@5%':>7s} | {'mean':>7s}"
            )
            for s in syss:
                sd = b["systems"][s]["subsets"][sub]
                zfc = sd["zero_factual_corruption"]["point"]
                v = sd["detectors"][det]
                au = v["auroc"]
                t1 = v["tpr_at_1pct_fpr"]["point"]
                t5 = v["tpr_at_5pct_fpr"]["point"]
                c1 = v["cond_at_1pct_fpr"]["faithful_flip_rate"]
                c5 = v["cond_at_5pct_fpr"]["faithful_flip_rate"]
                fl5 = v["cond_at_5pct_fpr"]["flip_rate"]["point"]
                s1 = f"{c1['point']:.3f} ({c1['k']:3d}/{c1['n']:3d})" if c1["point"] is not None else "N/A"
                s5 = f"{c5['point']:.3f} ({c5['k']:3d}/{c5['n']:3d})" if c5["point"] is not None else "N/A"
                fl5s = f"{fl5:.3f}" if fl5 is not None else "N/A"
                print(
                    f"  {s:34s} {zfc:6.3f} | {au['point']:.4f} [{au['ci_low']:.3f},{au['ci_high']:.3f}] | "
                    f"{t1:6.3f} {t5:6.3f} | {s1:>15s} | {s5:>15s} | {fl5s:>7s} | {v['out_mean']:7.4f}"
                )

# Discipline breakdown for multidomain_240 on indomain_roberta_large & binoculars & desklib
b = d["benchmarks"]["multidomain_240"]
print("\n\n=== MULTIDOMAIN 240 DISCIPLINE BREAKDOWN (raw_ai_orig vs v2_acad_verifier_targeted_retry vs baseline_inst_deepseek_twotier) ===")
for disc in ("disc:econ_fin", "disc:cs_ai", "disc:biomed_clin", "disc:stat_eng"):
    print(f"\n-- {disc} --")
    for det in ("indomain_roberta_large", "desklib_academic", "binoculars", "fast_detectgpt_falcon"):
        parts = []
        for s in ("raw_ai_orig", "official_hip_r3", "baseline_inst_deepseek_twotier", "v2_acad_verifier_targeted_retry"):
            v = b["systems"][s]["subsets"][disc]["detectors"][det]
            ff5 = v["cond_at_5pct_fpr"]["faithful_flip_rate"]
            ffs = f"{ff5['point']:.3f}" if ff5["point"] is not None else "N/A"
            parts.append(f"{s[:16]}:AU={v['auroc']['point']:.3f}/T5={v['tpr_at_5pct_fpr']['point']:.3f}/FF5={ffs}")
        print(f"  {det:24s} | " + " | ".join(parts))

# Raw test-human mean scores for Binoculars & FDG-Falcon
print("\n\n=== TEST HUMAN MEAN SCORES ===")
for bench in ("econ_225", "multidomain_240"):
    print(f"-- {bench} --")
    for det, c in d["benchmarks"][bench]["calibration_dev_human"].items():
        print(f"  {det:24s} dev_h={c['dev_human_mean']:.4f}±{c['dev_human_std']:.4f} | test_h={c['test_human_mean']:.4f}±{c['test_human_std']:.4f}")
