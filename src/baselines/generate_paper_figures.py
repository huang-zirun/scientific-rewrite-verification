#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate final publication-grade ACL 2027 empirical main figures (`fig3` and `fig4`)
directly from verified JSON outputs (zero hardcoded experimental numbers).

Exact ACL two-column target aspect ratios matching reserved figure* heights:
  - fig3_trilemma_and_twosided.{pdf,png}: width 6.5 in x height 2.3 in (rendered 7.6 x 2.68 in)
  - fig4_diagnostics.{pdf,png}:           width 6.5 in x height 2.1 in (rendered 7.8 x 2.52 in)
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
EXP_DIR = ROOT / "data" / "results"
FIG_DIR = ROOT / "papers" / "ACL2027-Draft" / "figures"

ANN_MAIN = EXP_DIR / "results" / "annotation_main_summary.json"
ANN_REVAL = EXP_DIR / "results" / "annotation_reval_54_summary.json"
PANEL_JSON = EXP_DIR / "detectors" / "results" / "panel_metrics_full.json"
FID_JSON = EXP_DIR / "baselines" / "results" / "all_systems_fidelity_metrics.json"
FULL_JUDGE_JSON = EXP_DIR / "baselines" / "results" / "blind_judge" / "full465_gemini_4_neon_medium_summary.json"
BINO_CACHE = EXP_DIR / "detectors" / "results" / "score_cache" / "det_binoculars.json"

MD_THREE_TIER_GEN = EXP_DIR / "three_tier" / "generations" / "md_ours_three_tier.jsonl"
MD_LONGCAT_GEN = EXP_DIR / "baselines" / "generations" / "md_inst_longcat_prompt.jsonl"
RAID_JSONL = ROOT / "supporting" / "econ_hip_v1" / "data" / "raid_abstracts_paired_200.jsonl"
MD_TEST_JSONL = ROOT / "supporting" / "multidomain_v2" / "data" / "test_quant_multidomain_en.jsonl"

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_ORANGE = "#E69F00"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_SKY = "#56B4E9"
OI_PURPLE = "#CC79A7"
OI_GREY = "#595959"
OI_DARK = "#222222"


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.6,
            "axes.titlesize": 8.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.7,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.72,
            "xtick.major.width": 0.68,
            "ytick.major.width": 0.68,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_fig3(
    ann_main: Dict[str, Any],
    ann_reval: Dict[str, Any],
    panel: Dict[str, Any],
    full_judge: Dict[str, Any] | None,
) -> None:
    # Target aspect ratio ~ 6.5 : 2.3 (~2.826) -> 7.8 x 2.76 in
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.8, 2.76), gridspec_kw={"width_ratios": [1.08, 1.04], "wspace": 0.34}
    )

    # ------------------------------------------------------------------
    # Panel (a): Resolution of the Fidelity-Usability-Robustness Trilemma
    # ------------------------------------------------------------------
    # Build unified 6-system data from annotation_main_summary + annotation_reval_54_summary + panel_metrics_full
    reval_3t = ann_reval["ours_three_tier"]["overall_36"]
    reval_3t_md = ann_reval["ours_three_tier"]["md_18"]

    sys_specs = [
        ("official_hip_r3", "official_hip_r3", "official_hip_r3", ["econ_225", "multidomain_240"], "Official HIP R3", OI_VERMILION, "s"),
        ("bertscore_bo4_hip", "bertscore_bo4_hip", "bertscore_bo4_hip", ["econ_225"], "BS-Bo4 (Econ)", OI_ORANGE, "^"),
        ("inst_deepseek_prompt", "baseline_inst_deepseek_prompt", "inst_deepseek_prompt", ["econ_225", "multidomain_240"], "DeepSeek Prompt", OI_SKY, "D"),
        ("inst_deepseek_twotier", "baseline_inst_deepseek_twotier", "inst_deepseek_twotier", ["multidomain_240"], "DeepSeek + Two-Tier", OI_BLUE, "P"),
        ("ours_final", "v2_acad_verifier_targeted_retry", "ours_wo_tier3", ["econ_225", "multidomain_240"], "Ours w/o Tier 3", "#66A61E", "o"),
        ("ours_three_tier", "ours_three_tier", "ours_three_tier", ["econ_225", "multidomain_240"], "Ours: Three-Tier", OI_GREEN, "*"),
    ]

    pts: Dict[str, Dict[str, Any]] = {}
    for ann_k, pm_k, fj_k, benches, label, color, marker in sys_specs:
        if ann_k == "ours_three_tier":
            x = reval_3t["faithful_rate"] * 100.0
            x_lo = (reval_3t["faithful_rate"] - reval_3t["faithful_ci95"][0]) * 100.0
            x_hi = (reval_3t["faithful_ci95"][1] - reval_3t["faithful_rate"]) * 100.0
            usable = reval_3t["usable_rate"] * 100.0
        else:
            a_obj = ann_main["by_system"][ann_k]
            x = a_obj["human_faithful_rate"] * 100.0
            x_lo = (a_obj["human_faithful_rate"] - a_obj["human_faithful_ci95"][0]) * 100.0
            x_hi = (a_obj["human_faithful_ci95"][1] - a_obj["human_faithful_rate"]) * 100.0
            usable = a_obj["usable_rate"] * 100.0

        indep_vals = [
            panel["benchmarks"][b]["systems"][pm_k]["subsets"]["all"]["detectors"]["indep_roberta_large"]["cond_at_5pct_fpr"]["faithful_flip_rate"]["point"] * 100.0
            for b in benches
        ]
        y = float(np.mean(indep_vals))

        # Full-465 Gemini-4 calibrated judge faithful rate (optional annotation)
        j_faith = None
        if full_judge:
            if len(benches) == 2 and fj_k in full_judge["benchmarks"]["combined_465"]:
                j_faith = full_judge["benchmarks"]["combined_465"][fj_k]["slices"]["all"]["faithful_rate"] * 100.0
            elif len(benches) == 1 and fj_k in full_judge["benchmarks"][benches[0]]:
                j_faith = full_judge["benchmarks"][benches[0]][fj_k]["slices"]["all"]["faithful_rate"] * 100.0

        pts[ann_k] = {
            "label": label,
            "x": x,
            "x_lo": x_lo,
            "x_hi": x_hi,
            "y": y,
            "usable": usable,
            "j_faith": j_faith,
            "color": color,
            "marker": marker,
        }

    # Draw trajectory arrow from Ours w/o Tier 3 -> Ours: Three-Tier
    p2t = pts["ours_final"]
    p3t = pts["ours_three_tier"]
    ax_a.annotate(
        "",
        xy=(p3t["x"] - 1.4, p3t["y"] + 4.5),
        xytext=(p2t["x"] + 2.4, p2t["y"] - 2.0),
        arrowprops=dict(arrowstyle="-|>", color=OI_GREEN, lw=1.35, ls="--", connectionstyle="arc3,rad=-0.16"),
        zorder=3,
    )
    ax_a.text(
        98.5, 82.0, "+Tier 3\n(Critic)", ha="center", va="center",
        fontsize=6.0, color=OI_GREEN, fontweight="bold", zorder=4
    )

    # Plot markers + Wilson horizontal CIs
    for k, p in pts.items():
        ax_a.errorbar(
            p["x"], p["y"], xerr=[[p["x_lo"]], [p["x_hi"]]], fmt="none", ecolor=p["color"],
            elinewidth=0.95, capsize=2.0, alpha=0.55, zorder=2
        )
        if k == "ours_three_tier":
            ax_a.scatter(
                [p["x"]], [p["y"]], s=185, marker="*", facecolor=OI_GREEN, edgecolor=OI_DARK,
                linewidth=0.85, zorder=6
            )
        else:
            msize = 40 + 1.15 * p["usable"]
            face = "white" if p["usable"] < 1.0 else p["color"]
            lw = 1.45 if p["usable"] < 1.0 else 0.85
            ax_a.scatter(
                [p["x"]], [p["y"]], s=msize, marker=p["marker"], facecolor=face,
                edgecolor=p["color"] if p["usable"] < 1.0 else OI_DARK,
                linewidth=lw, zorder=4
            )

    # Disjoint callout boxes with zero overlaps and non-crossing leaders
    callouts = {
        "ours_final": (31.0, 88.0, "center", "center", f"Ours w/o Tier 3\nU {p2t['usable']:.1f}% | FF {p2t['y']:.1f}%"),
        "ours_three_tier": (
            40.5, 62.0, "center", "center",
            f"Ours: Three-Tier (★)\nF {p3t['x']:.1f}% | U {p3t['usable']:.1f}% (MD {reval_3t_md['usable_rate']*100:.1f}%)"
            + (f"\nJ465 {p3t['j_faith']:.1f}% | FF {p3t['y']:.1f}%" if p3t["j_faith"] is not None else f"\nFF {p3t['y']:.1f}%")
        ),
        "official_hip_r3": (0.5, 42.0, "left", "center", f"Official HIP R3\nU 0% | FF {pts['official_hip_r3']['y']:.1f}%"),
        "bertscore_bo4_hip": (39.5, 28.0, "center", "center", f"BS-Bo4 (Econ)\nU 0% | FF {pts['bertscore_bo4_hip']['y']:.1f}%"),
        "inst_deepseek_twotier": (70.5, 18.5, "center", "center", f"DeepSeek + 2T\nU {pts['inst_deepseek_twotier']['usable']:.1f}% | FF {pts['inst_deepseek_twotier']['y']:.1f}%"),
        "inst_deepseek_prompt": (106.5, 38.0, "right", "center", f"DeepSeek Prompt\nU {pts['inst_deepseek_prompt']['usable']:.1f}% | FF {pts['inst_deepseek_prompt']['y']:.1f}%"),
    }

    for k, (tx, ty, ha, va, txt) in callouts.items():
        p = pts[k]
        rad = 0.12 if k == "inst_deepseek_twotier" else (-0.10 if k == "inst_deepseek_prompt" else (0.06 if k == "ours_three_tier" else 0.0))
        ax_a.annotate(
            txt,
            xy=(p["x"], p["y"]),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va=va,
            fontsize=5.9 if k != "ours_three_tier" else 6.1,
            fontweight="bold" if k == "ours_three_tier" else "normal",
            color=OI_DARK,
            bbox=dict(
                boxstyle="round,pad=0.20",
                fc="#F0FAF6" if k == "ours_three_tier" else "white",
                ec=p["color"],
                lw=1.05 if k == "ours_three_tier" else 0.65,
                alpha=0.96,
            ),
            arrowprops=dict(
                arrowstyle="-", color=p["color"], lw=0.75, shrinkA=2, shrinkB=5,
                connectionstyle=f"arc3,rad={rad}"
            ),
            zorder=5,
        )

    ax_a.set_xlim(-2, 108)
    ax_a.set_ylim(-8, 105)
    ax_a.set_xlabel("Blind Human Faithful (%)  [Wilson 95% CI]")
    ax_a.set_ylabel("Indep-B Faithful & Flipped @5% (%)")
    ax_a.set_title("(a) Fidelity–Usability–Robustness Trilemma", pad=6)
    ax_a.grid(True, linestyle=":", alpha=0.45, linewidth=0.55)

    # ------------------------------------------------------------------
    # Panel (b): Two-Sided Test — Human Rewrites (MultiDomain N=240)
    # ------------------------------------------------------------------
    det_specs = [
        ("indomain_roberta_large", "Static-RoB"),
        ("adaptive_roberta_large", "Adapt-A"),
        ("indep_roberta_large", "Indep-B"),
        ("desklib_academic", "Desklib"),
    ]
    md_cal = panel["benchmarks"]["multidomain_240"]["calibration_dev_human"]
    md_ts = panel["twosided_human_controls"]["multidomain_240"]

    series_specs = [
        ("Unmodified Human", OI_GREY, None),
        ("Ours: Three-Tier", OI_GREEN, "ours_three_tier"),
        ("DeepSeek Prompt", OI_SKY, "deepseek"),
        ("LongCat Prompt", OI_VERMILION, "longcat"),
    ]

    x_pos = np.arange(len(det_specs))
    width = 0.20
    ax_b.axhline(5.0, color=OI_DARK, linestyle="--", linewidth=0.82, alpha=0.7, zorder=1)

    for s_idx, (s_label, s_color, ts_key) in enumerate(series_specs):
        vals, err_lo, err_hi = [], [], []
        for det_key, _ in det_specs:
            if ts_key is None:
                m = md_cal[det_key]["test_human_fpr_at_5pct_tau"]
            else:
                m = md_ts[ts_key]["detectors"][det_key]["emp_fpr_at_5pct_tau"]
            pt = m["point"] * 100.0
            vals.append(pt)
            err_lo.append(max(0.0, pt - m["ci_low"] * 100.0))
            err_hi.append(max(0.0, m["ci_high"] * 100.0 - pt))

        offsets = x_pos + (s_idx - 1.5) * width
        ax_b.bar(
            offsets, vals, width=width * 0.90, color=s_color, edgecolor=OI_DARK,
            linewidth=0.48, label=s_label, zorder=3
        )
        ax_b.errorbar(
            offsets, vals, yerr=[err_lo, err_hi], fmt="none", ecolor=OI_DARK,
            elinewidth=0.62, capsize=1.3, zorder=4
        )
        for d_i, (bx, bv, eh) in enumerate(zip(offsets, vals, err_hi)):
            lbl = f"{int(math.floor(bv + 0.5))}" if bv >= 15 else f"{bv:.1f}"
            y_pad = 1.9
            x_nudge = 0.0
            if d_i == 0 and s_idx == 0:
                y_pad = 2.8
            elif d_i == 1 and s_idx == 0:
                x_nudge = -0.03
            elif d_i == 1 and s_idx == 1:
                x_nudge = 0.03
            elif d_i == 3 and s_idx == 1:
                y_pad = 3.2
            ax_b.text(bx + x_nudge, bv + eh + y_pad, lbl, ha="center", va="bottom", fontsize=5.6, color=OI_DARK)

    ax_b.annotate(
        "Nominal 5% FPR",
        xy=(2.58, 5.0),
        xytext=(2.96, 44.0),
        ha="center",
        va="bottom",
        fontsize=6.1,
        color=OI_DARK,
        style="italic",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#BBBBBB", lw=0.58, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=OI_DARK, lw=0.68, connectionstyle="arc3,rad=0.15"),
        zorder=5,
    )

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([d[1] for d in det_specs])
    ax_b.set_ylim(0, 134)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Empirical Human FPR @ τ₅% (%)")
    ax_b.set_title("(b) Two-Sided Test: Human Rewrites (MD, N=240)", pad=6)
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.45, linewidth=0.55)
    ax_b.legend(
        loc="upper center", frameon=True, facecolor="white", framealpha=0.95,
        edgecolor="#CCCCCC", ncol=2, columnspacing=0.9, handlelength=1.05,
        borderpad=0.25, bbox_to_anchor=(0.5, 0.995)
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig3_trilemma_and_twosided.pdf")
    fig.savefig(FIG_DIR / "fig3_trilemma_and_twosided.png", dpi=300)
    plt.close(fig)
    print("Saved fig3_trilemma_and_twosided.{pdf,png}")


def build_fig4(
    ann_main: Dict[str, Any],
    ann_reval: Dict[str, Any],
    panel: Dict[str, Any],
    fid: Dict[str, Any],
) -> None:
    # Target aspect ratio ~ 6.5 : 2.1 (~3.095) -> 7.9 x 2.55 in
    fig = plt.figure(figsize=(7.9, 2.55))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.02, 1.00, 1.16], wspace=0.50)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    pos_b = ax_b.get_position()
    ax_b.set_position([pos_b.x0 - 0.024, pos_b.y0, pos_b.width, pos_b.height])

    # ------------------------------------------------------------------
    # Panel (a): Tier-by-Tier Human Audit Ablation & Critic Capacity
    # ------------------------------------------------------------------
    hip = ann_main["by_system"]["official_hip_r3"]
    wo3 = ann_main["by_system"]["ours_final"]
    t3 = ann_reval["ours_three_tier"]["overall_36"]
    mc = ann_reval["paired_mcnemar_vs_wo_tier3"]

    stages = ["HIP R3", "Ours\nw/o T3", "Ours:\n3-Tier"]
    f_vals = [hip["human_faithful_rate"] * 100, wo3["human_faithful_rate"] * 100, t3["faithful_rate"] * 100]
    u_vals = [hip["usable_rate"] * 100, wo3["usable_rate"] * 100, t3["usable_rate"] * 100]

    x_a = np.arange(len(stages))
    w_a = 0.34
    off_a = 0.19
    ax_a.bar(x_a - off_a, f_vals, width=w_a, color=OI_BLUE, edgecolor=OI_DARK, linewidth=0.5, label="Faithful", zorder=3)
    ax_a.bar(x_a + off_a, u_vals, width=w_a, color=OI_GREEN, edgecolor=OI_DARK, linewidth=0.5, label="Usable", zorder=3)

    for i, (fv, uv) in enumerate(zip(f_vals, u_vals)):
        ax_a.text(i - off_a - 0.02, fv + 1.8, f"{fv:.1f}%", ha="center", va="bottom", fontsize=5.3, color=OI_BLUE, fontweight="bold")
        u_x = i + off_a + (0.09 if i in (0, 1) else 0.06)
        ax_a.text(u_x, uv + 1.8, f"{uv:.1f}%", ha="center", va="bottom", fontsize=5.3, color=OI_GREEN, fontweight="bold")

    # Clean significance bracket for Faithful (Ours w/o T3 -> Ours 3-Tier)
    p_f = mc["faithful"]["exact_p"]
    p_u = mc["usable"]["exact_p"]
    df_pp = f_vals[2] - f_vals[1]
    du_pp = u_vals[2] - u_vals[1]
    bx1, bx2 = 1.0 - off_a, 2.0 - off_a
    by_top = 110.0
    ax_a.plot([bx1, bx1, bx2, bx2], [87.5, by_top, by_top, 105.5], color=OI_BLUE, lw=0.75, zorder=4)
    ax_a.text(
        0.5 * (bx1 + bx2), by_top + 1.5, f"+{df_pp:.1f}pp (p={p_f:.3f})",
        ha="center", va="bottom", fontsize=5.3, color=OI_BLUE, fontweight="bold", zorder=5
    )

    # Clean non-crossing Usable significance callout in open space above green 3-Tier bar
    p_u_str = "p<0.001" if p_u < 0.001 else f"p={p_u:.3f}"
    ax_a.text(
        2.39, 73.0, f"+{du_pp:.1f}pp\n({p_u_str})",
        ha="center", va="center", fontsize=5.2, color=OI_GREEN, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", fc="#F0FAF6", ec=OI_GREEN, lw=0.55),
        zorder=5
    )

    ax_a.set_xlim(-0.48, 2.78)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(stages, fontsize=6.6)
    ax_a.set_ylim(0, 140)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_ylabel("Blind Human Rate (%)")
    ax_a.set_title("(a) Tier-by-Tier Audit Gain", pad=6)
    ax_a.grid(True, axis="y", linestyle=":", alpha=0.45, linewidth=0.55)
    ax_a.legend(
        loc="upper center", frameon=True, facecolor="white", framealpha=0.95,
        edgecolor="#CCC", fontsize=5.8, ncol=2, columnspacing=0.8, handlelength=0.95,
        borderpad=0.22, bbox_to_anchor=(0.5, 0.995)
    )

    # ------------------------------------------------------------------
    # Panel (b): Training Restructuring-Depth Copying Shortcut (Econ-225)
    # ------------------------------------------------------------------
    s_mix = "v1_mixed_ablation_sft"
    s_hi = "v1_econ_sft_only"

    mix_vals = [
        fid["econ_225"][s_mix]["slices"]["all"]["ncr"]["mean"] * 100,
        fid["econ_225"][s_mix]["slices"]["subset_G"]["ncr"]["mean"] * 100,
        panel["benchmarks"]["econ_225"]["systems"][s_mix]["subsets"]["G"]["detectors"]["indep_roberta_large"]["cond_at_5pct_fpr"]["faithful_flip_rate"]["point"] * 100,
        panel["benchmarks"]["econ_225"]["systems"][s_mix]["subsets"]["G"]["detectors"]["indomain_roberta_large"]["cond_at_5pct_fpr"]["faithful_flip_rate"]["point"] * 100,
    ]
    hi_vals = [
        fid["econ_225"][s_hi]["slices"]["all"]["ncr"]["mean"] * 100,
        fid["econ_225"][s_hi]["slices"]["subset_G"]["ncr"]["mean"] * 100,
        panel["benchmarks"]["econ_225"]["systems"][s_hi]["subsets"]["G"]["detectors"]["indep_roberta_large"]["cond_at_5pct_fpr"]["faithful_flip_rate"]["point"] * 100,
        panel["benchmarks"]["econ_225"]["systems"][s_hi]["subsets"]["G"]["detectors"]["indomain_roberta_large"]["cond_at_5pct_fpr"]["faithful_flip_rate"]["point"] * 100,
    ]

    m_labels = ["NCR\n(All)", "NCR\n(G)", "Indep-B\nFF(G)", "Static\nFF(G)"]
    x_b = np.arange(len(m_labels))
    w_b = 0.34
    off_b = 0.185
    ax_b.bar(x_b - off_b, mix_vals, width=w_b, color=OI_ORANGE, edgecolor=OI_DARK, linewidth=0.5, label="50% Shallow Mix", zorder=3)
    ax_b.bar(x_b + off_b, hi_vals, width=w_b, color=OI_BLUE, edgecolor=OI_DARK, linewidth=0.5, label="100% High-Restr.", zorder=3)

    for i, (mv, hv) in enumerate(zip(mix_vals, hi_vals)):
        ax_b.text(i - off_b - 0.03, mv + 1.5, f"{mv:.1f}", ha="center", va="bottom", fontsize=5.5, color=OI_DARK)
        ax_b.text(i + off_b + 0.02, hv + 1.5, f"{hv:.1f}", ha="center", va="bottom", fontsize=5.5, color=OI_BLUE, fontweight="bold")

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(m_labels, fontsize=6.5)
    ax_b.set_ylim(0, 96)
    ax_b.set_yticks([0, 20, 40, 60, 80])
    ax_b.set_ylabel("Percentage (%)")
    ax_b.set_title("(b) Copying Shortcut Ablation", pad=6)
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.45, linewidth=0.55)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCC", fontsize=6.0, borderpad=0.22)

    # ------------------------------------------------------------------
    # Panel (c): Binoculars B(x) Polarity Reversal Mechanism
    # ------------------------------------------------------------------
    bino_scores = json.loads(BINO_CACHE.read_text(encoding="utf-8"))["scores"]

    def _raw_b(texts: List[str]) -> np.ndarray:
        vals = []
        for t in texts:
            h = hashlib.sha1(t.encode("utf-8")).hexdigest()
            if h in bino_scores:
                vals.append(-float(bino_scores[h]))
        return np.asarray(vals, dtype=np.float64)

    raid_rows = load_jsonl(RAID_JSONL)
    md_rows = load_jsonl(MD_TEST_JSONL)
    ds_orig = [
        r["ai_h2l_text"] for r in md_rows if "deepseek" in str(r.get("ai_h2l_model", "")).lower()
    ] + [
        r["ai_gen_text"] for r in md_rows if r.get("ai_gen_text") and "deepseek" in str(r.get("ai_gen_model", "")).lower()
    ]
    gm_orig = [
        r["ai_h2l_text"] for r in md_rows if "gemini" in str(r.get("ai_h2l_model", "")).lower()
    ] + [
        r["ai_gen_text"] for r in md_rows if r.get("ai_gen_text") and "gemini" in str(r.get("ai_gen_model", "")).lower()
    ]

    groups = [
        ("RAID AI", _raw_b([r["text"] for r in raid_rows if str(r["label"]).lower() != "human"]), OI_GREY),
        ("RAID Human", _raw_b([r["text"] for r in raid_rows if str(r["label"]).lower() == "human"]), OI_DARK),
        ("Quant. Human", _raw_b([r["human_text"] for r in md_rows]), OI_BLUE),
        ("DeepSeek AI", _raw_b(ds_orig), OI_ORANGE),
        ("LongCat AI", _raw_b([r["output_text"] for r in load_jsonl(MD_LONGCAT_GEN)]), OI_VERMILION),
        ("Gemini AI", _raw_b(gm_orig), OI_PURPLE),
        ("Ours: 3-Tier", _raw_b([r["output_text"] for r in load_jsonl(MD_THREE_TIER_GEN)]), OI_GREEN),
    ]

    y_c = np.arange(len(groups))
    ax_c.axvspan(0.50, 0.9015, color="#FDECEA", alpha=0.55, zorder=0)
    ax_c.axvline(0.9015, color=OI_VERMILION, linestyle="--", linewidth=0.88, zorder=1)
    ax_c.text(0.888, 0.05, "Official τ\n(0.9015)", ha="right", va="bottom", fontsize=5.6, color=OI_VERMILION)
    ax_c.text(0.71, 6.48, "← AI", ha="center", va="center", fontsize=6.2, color=OI_VERMILION, fontweight="bold")
    ax_c.text(1.07, 6.48, "Human →", ha="center", va="center", fontsize=6.2, color=OI_BLUE, fontweight="bold")
    ax_c.axhline(1.5, color="#BBBBBB", linestyle="-", linewidth=0.62, zorder=1)

    for idx, (g_lbl, arr, col) in enumerate(groups):
        mean_v = float(arr.mean())
        std_v = float(arr.std(ddof=1))
        q25, q75 = np.percentile(arr, [25, 75])
        ax_c.plot([mean_v - std_v, mean_v + std_v], [idx, idx], color=col, linewidth=1.05, alpha=0.65, zorder=2)
        ax_c.plot([q25, q75], [idx, idx], color=col, linewidth=3.0, solid_capstyle="round", alpha=0.85, zorder=3)
        ax_c.scatter([mean_v], [idx], s=24, color="white", edgecolor=col, linewidth=1.25, zorder=4)
        ax_c.text(mean_v + std_v + 0.015, idx, f"{mean_v:.3f}", ha="left", va="center", fontsize=5.8, color=OI_DARK)

    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([g[0] for g in groups], fontsize=6.5)
    ax_c.set_xlim(0.52, 1.29)
    ax_c.set_xticks([0.6, 0.8, 1.0, 1.2])
    ax_c.set_ylim(-0.6, 6.9)
    ax_c.set_xlabel("Binoculars B(x)  [mean, IQR, ±1 SD]")
    ax_c.set_title("(c) Zero-Shot Polarity Inversion", pad=6)
    ax_c.grid(True, axis="x", linestyle=":", alpha=0.45, linewidth=0.55)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig4_diagnostics.pdf")
    fig.savefig(FIG_DIR / "fig4_diagnostics.png", dpi=300)
    plt.close(fig)
    print("Saved fig4_diagnostics.{pdf,png}")


def main() -> None:
    setup_style()
    ann_main = json.loads(ANN_MAIN.read_text(encoding="utf-8"))
    ann_reval = json.loads(ANN_REVAL.read_text(encoding="utf-8"))
    panel = json.loads(PANEL_JSON.read_text(encoding="utf-8"))
    fid = json.loads(FID_JSON.read_text(encoding="utf-8"))
    full_judge = json.loads(FULL_JUDGE_JSON.read_text(encoding="utf-8")) if FULL_JUDGE_JSON.exists() else None
    build_fig3(ann_main, ann_reval, panel, full_judge)
    build_fig4(ann_main, ann_reval, panel, fid)


if __name__ == "__main__":
    main()
