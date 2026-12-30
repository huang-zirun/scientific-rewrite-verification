#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate publication-grade ACL 2027 figures (Figures 3 and 4) directly from
verified JSON outputs with a unified 4-role academic palette across Figures 1--4:
  - PROVE (Full):        Teal (#009E73)
  - PROVE w/o Critic:    Light Teal (#66C2A5)
  - Prompt / Modern AI:  Orange family (#E69F00 / #D55E00 / #C2410C)
  - Traditional / Human: Gray family (#334155 / #64748B / #94A3B8)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
EXP_DIR = ROOT / "data" / "results"
FIG_DIR = ROOT / "papers" / "ACL2027-Draft" / "figures"

ANN_MAIN = EXP_DIR / "results" / "annotation_main_summary.json"
ANN_REVAL = EXP_DIR / "results" / "annotation_reval_54_summary.json"
PANEL_JSON = EXP_DIR / "detectors" / "results" / "panel_metrics_full.json"
FID_JSON = EXP_DIR / "baselines" / "results" / "all_systems_fidelity_metrics.json"
FULL_JUDGE_JSON = (
    EXP_DIR / "baselines" / "results" / "blind_judge" / "full465_gemini_4_neon_medium_summary.json"
)
BINO_CACHE = EXP_DIR / "detectors" / "results" / "score_cache" / "det_binoculars.json"

MD_THREE_TIER_GEN = EXP_DIR / "three_tier" / "generations" / "md_ours_three_tier.jsonl"
MD_LONGCAT_GEN = EXP_DIR / "baselines" / "generations" / "md_inst_longcat_prompt.jsonl"
RAID_JSONL = ROOT / "supporting" / "econ_hip_v1" / "data" / "raid_abstracts_paired_200.jsonl"
MD_TEST_JSONL = ROOT / "supporting" / "multidomain_v2" / "data" / "test_quant_multidomain_en.jsonl"

# ---------------------------------------------------------------------------
# Unified 4-role colorblind-safe palette aligned with Figures 1 & 2
# ---------------------------------------------------------------------------
# 1. PROVE (Full) - Teal
PROVE_TEAL = "#009E73"
PROVE_DARK = "#065F46"
PROVE_TINT = "#ECFDF5"
PROVE_BORDER = "#A7F3D0"

# 2. PROVE w/o Critic - Lighter Teal (same hue family)
PROVE_LIGHT = "#66C2A5"
PROVE_LIGHT_ERR = "#2A9D8F"

# 3. Prompt / Modern AI baselines - Orange family (solid contrast in color & grayscale)
PROMPT_AMBER = "#D97706"      # DeepSeek Prompt / DeepSeek AI
PROMPT_ORANGE = "#D55E00"     # LongCat Prompt / DeepSeek + Rule & DeB / LongCat AI
PROMPT_BURNT = "#9A3412"      # Gemini AI (deeper warm orange shade)

# 4. Traditional baselines & Human references - Gray family
GRAY_DARK = "#334155"         # Unmodified Human / Quant. Human
GRAY_MID = "#64748B"          # Official HIP R3 / RAID Human
GRAY_LIGHT = "#94A3B8"        # BS-Bo4 / RAID AI
GRAY_HATCH_BG = "#E2E8F0"     # Shallow edits bar fill

# Alert / Threshold & Neutral UI chrome
ALERT_RED = "#B91C1C"
ALERT_TINT = "#FEE2E2"
INK_DARK = "#0F172A"
AXIS_EDGE = "#334155"
GRID_COLOR = "#CBD5E1"

# Unified typography constants shared across Figures 3 and 4 (same canvas width 6.85 in)
TITLE_FS = 9.2
LABEL_FS = 8.4
TICK_FS = 7.7
LEGEND_FS = 7.0
ANNO_FS = 6.7
ANNO_BOLD_FS = 7.0


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.titlesize": TITLE_FS,
            "axes.titleweight": "bold",
            "axes.labelsize": LABEL_FS,
            "xtick.labelsize": TICK_FS,
            "ytick.labelsize": TICK_FS,
            "legend.fontsize": LEGEND_FS,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": AXIS_EDGE,
            "axes.linewidth": 0.78,
            "xtick.major.width": 0.72,
            "ytick.major.width": 0.72,
            "xtick.color": INK_DARK,
            "ytick.color": INK_DARK,
            "text.color": INK_DARK,
            "axes.labelcolor": INK_DARK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_fig3(
    ann_main: Dict[str, Any],
    ann_reval: Dict[str, Any],
    panel: Dict[str, Any],
) -> None:
    fig = plt.figure(figsize=(6.85, 2.48))
    gs_outer = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1.02, 1.12], wspace=0.36
    )
    ax_a = fig.add_subplot(gs_outer[0, 0])

    # Panel (b) uses a broken x-axis: left [0, 32%] for safe zone & Desklib, right [74, 108%] for LLM spike
    gs_b = gs_outer[0, 1].subgridspec(1, 2, width_ratios=[1.36, 1.00], wspace=0.065)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1], sharey=ax_b1)

    # ------------------------------------------------------------------
    # Panel (a): Direct-labelled scatter plot with thin Wilson 95% CIs
    # ------------------------------------------------------------------
    reval_3t = ann_reval["ours_three_tier"]["overall_36"]

    sys_specs = [
        ("official_hip_r3", "official_hip_r3", ["econ_225", "multidomain_240"], "Official HIP R3", GRAY_MID, "s", 40),
        ("bertscore_bo4_hip", "bertscore_bo4_hip", ["econ_225"], "HIP + BERTScore", GRAY_LIGHT, "^", 46),
        ("inst_deepseek_prompt", "baseline_inst_deepseek_prompt", ["econ_225", "multidomain_240"], "DeepSeek Prompt", PROMPT_AMBER, "D", 42),
        ("inst_deepseek_twotier", "baseline_inst_deepseek_twotier", ["multidomain_240"], "DeepSeek + Rule & DeB", PROMPT_ORANGE, "P", 50),
        ("ours_final", "v2_acad_verifier_targeted_retry", ["econ_225", "multidomain_240"], "Ours without Critic", PROVE_LIGHT, "o", 52),
        ("ours_three_tier", "ours_three_tier", ["econ_225", "multidomain_240"], "Ours (Full)", PROVE_TEAL, "*", 145),
    ]

    pts: Dict[str, Dict[str, Any]] = {}
    for ann_k, pm_k, benches, label, color, marker, msize in sys_specs:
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
            panel["benchmarks"][b]["systems"][pm_k]["subsets"]["all"]["detectors"]["indep_roberta_large"][
                "cond_at_5pct_fpr"
            ]["faithful_flip_rate"]["point"]
            * 100.0
            for b in benches
        ]
        y = float(np.mean(indep_vals))

        pts[ann_k] = {
            "label": label,
            "x": x,
            "x_lo": x_lo,
            "x_hi": x_hi,
            "y": y,
            "usable": usable,
            "color": color,
            "marker": marker,
            "msize": msize,
        }

    # Subtle top-right target zone
    ax_a.fill_between([80, 108], 50, 104, color=PROVE_TINT, alpha=0.68, zorder=0)
    ax_a.plot([80, 80], [50, 104], color=PROVE_BORDER, linestyle="--", linewidth=0.72, zorder=1)
    ax_a.plot([80, 108], [50, 50], color=PROVE_BORDER, linestyle="--", linewidth=0.72, zorder=1)
    ax_a.text(
        106.2,
        101.2,
        "Target Zone",
        ha="right",
        va="top",
        fontsize=6.4,
        color=PROVE_DARK,
        style="italic",
        alpha=0.90,
        zorder=2,
    )

    # "+Critic" trajectory arrow from PROVE w/o Critic -> PROVE (Full)
    p2t = pts["ours_final"]
    p3t = pts["ours_three_tier"]
    ax_a.annotate(
        "",
        xy=(p3t["x"] - 1.0, p3t["y"] + 4.8),
        xytext=(p2t["x"] + 2.8, p2t["y"] - 2.0),
        arrowprops=dict(
            arrowstyle="-|>",
            color=PROVE_TEAL,
            lw=1.25,
            ls="--",
            connectionstyle="arc3,rad=-0.20",
        ),
        zorder=3,
    )
    ax_a.text(
        93.5,
        82.0,
        "+Critic",
        ha="center",
        va="center",
        fontsize=6.9,
        color=PROVE_DARK,
        fontweight="bold",
        zorder=4,
    )

    # Plot thin Wilson 95% CI horizontal error bars + uniform solid markers
    for k, p in pts.items():
        err_col = PROVE_LIGHT_ERR if k == "ours_final" else p["color"]
        ax_a.errorbar(
            p["x"],
            p["y"],
            xerr=[[p["x_lo"]], [p["x_hi"]]],
            fmt="none",
            ecolor=err_col,
            elinewidth=0.78,
            capsize=1.8,
            capthick=0.75,
            alpha=0.72,
            zorder=2,
        )
        edge_col = PROVE_DARK if k == "ours_final" else INK_DARK
        lw = 0.85 if k in ("ours_three_tier", "ours_final") else 0.70
        ax_a.scatter(
            [p["x"]],
            [p["y"]],
            s=p["msize"],
            marker=p["marker"],
            facecolor=p["color"],
            edgecolor=edge_col,
            linewidth=lw,
            zorder=6 if k == "ours_three_tier" else 4,
        )

    # Clean direct short labels with thin leader lines (no heavy boxes, zero crossings)
    # (tx, ty, ha, va, rad, text, text_color, is_bold)
    direct_labels = {
        "ours_final": (
            50.0,
            88.5,
            "right",
            "center",
            -0.06,
            f"Ours without Critic\n(U {p2t['usable']:.1f}%)",
            PROVE_DARK,
            False,
        ),
        "ours_three_tier": (
            65.0,
            61.0,
            "right",
            "center",
            0.05,
            f"Ours (Full)\n(U {p3t['usable']:.1f}%)",
            PROVE_DARK,
            True,
        ),
        "official_hip_r3": (
            1.5,
            45.5,
            "left",
            "center",
            -0.04,
            "Official HIP R3\n(U 0%)",
            GRAY_DARK,
            False,
        ),
        "bertscore_bo4_hip": (
            36.5,
            29.5,
            "center",
            "center",
            0.03,
            "HIP + BERTScore\n(U 0%)",
            GRAY_DARK,
            False,
        ),
        "inst_deepseek_twotier": (
            85.5,
            41.0,
            "right",
            "center",
            0.13,
            f"DeepSeek + Rule & DeB\n(U {pts['inst_deepseek_twotier']['usable']:.1f}%)",
            "#9A3412",
            False,
        ),
        "inst_deepseek_prompt": (
            106.5,
            21.5,
            "right",
            "center",
            -0.06,
            f"DeepSeek Prompt\n(U {pts['inst_deepseek_prompt']['usable']:.1f}%)",
            "#92400E",
            False,
        ),
    }

    halo = [pe.withStroke(linewidth=2.0, foreground="white", alpha=0.92)]
    for k, (tx, ty, ha, va, rad, txt, txt_col, is_bold) in direct_labels.items():
        p = pts[k]
        line_col = PROVE_LIGHT_ERR if k == "ours_final" else p["color"]
        ann = ax_a.annotate(
            txt,
            xy=(p["x"], p["y"]),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va=va,
            fontsize=ANNO_BOLD_FS if is_bold else ANNO_FS,
            fontweight="bold" if is_bold else "normal",
            color=txt_col,
            linespacing=1.12,
            arrowprops=dict(
                arrowstyle="-",
                color=line_col,
                lw=0.85 if is_bold else 0.65,
                alpha=0.85,
                shrinkA=2.5,
                shrinkB=5.5 if k == "ours_three_tier" else 4.2,
                connectionstyle=f"arc3,rad={rad}",
            ),
            zorder=7 if is_bold else 5,
        )
        ann.set_path_effects(halo)

    ax_a.set_xlim(-2, 108)
    ax_a.set_ylim(-8, 104)
    ax_a.set_xticks([0, 20, 40, 60, 80, 100])
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_xlabel("Blind Human Faithfulness (%) [95% CI]", labelpad=4)
    ax_a.set_ylabel("Indep. RoBERTa Pass@5% (%)", labelpad=4)
    ax_a.set_title("(a) Faithfulness, Usability & Detector Pass", pad=6)
    ax_a.grid(True, linestyle=":", color=GRID_COLOR, alpha=0.72, linewidth=0.55)

    # ------------------------------------------------------------------
    # Panel (b): Horizontal Cleveland dot plot with broken x-axis & 5% ref
    # ------------------------------------------------------------------
    det_specs = [
        ("desklib_academic", "Desklib"),
        ("indep_roberta_large", "Indep. RoB."),
        ("adaptive_roberta_large", "Retrained RoB."),
        ("indomain_roberta_large", "Domain RoB."),
    ]
    md_cal = panel["benchmarks"]["multidomain_240"]["calibration_dev_human"]
    md_ts = panel["twosided_human_controls"]["multidomain_240"]

    # Unified colors & distinct markers; top-to-bottom dodge within each detector row
    series_specs = [
        ("Ours (Full)", PROVE_TEAL, "*", 62, +0.255, "ours_three_tier"),
        ("Unmodified Human", GRAY_DARK, "o", 26, +0.085, None),
        ("DeepSeek Prompt", PROMPT_AMBER, "D", 24, -0.085, "deepseek"),
        ("LongCat Prompt", PROMPT_ORANGE, "s", 24, -0.255, "longcat"),
    ]

    # Safe zone shading & 5% nominal threshold line on left axis
    ax_b1.axvspan(-1.2, 5.0, color=PROVE_TINT, alpha=0.85, zorder=0)
    ax_b1.axvline(5.0, color=PROVE_TEAL, linestyle="--", linewidth=1.05, alpha=0.92, zorder=1)
    ax_b1.text(
        6.0,
        3.56,
        "5% nominal",
        ha="left",
        va="center",
        fontsize=6.3,
        color=PROVE_DARK,
        fontweight="bold",
        style="italic",
        zorder=5,
    )

    # Subtle row dividers across both broken-axis panes
    for sep_y in (0.5, 1.5, 2.5):
        ax_b1.axhline(sep_y, color="#E2E8F0", linewidth=0.65, zorder=0)
        ax_b2.axhline(sep_y, color="#E2E8F0", linewidth=0.65, zorder=0)

    # Plot dots, 95% bootstrap CIs, and non-overlapping value labels
    for s_label, s_color, s_marker, s_size, y_off, ts_key in series_specs:
        is_prove = ts_key == "ours_three_tier"
        for d_idx, (det_key, _) in enumerate(det_specs):
            if ts_key is None:
                m = md_cal[det_key]["test_human_fpr_at_5pct_tau"]
            else:
                m = md_ts[ts_key]["detectors"][det_key]["emp_fpr_at_5pct_tau"]

            val = m["point"] * 100.0
            ci_lo = m["ci_low"] * 100.0
            ci_hi = m["ci_high"] * 100.0
            err_lo = max(0.0, val - ci_lo)
            err_hi = max(0.0, ci_hi - val)
            yy = d_idx + y_off

            target_ax = ax_b1 if val < 50.0 else ax_b2
            target_ax.errorbar(
                val,
                yy,
                xerr=[[err_lo], [err_hi]],
                fmt="none",
                ecolor=s_color,
                elinewidth=0.90 if is_prove else 0.78,
                capsize=1.5,
                capthick=0.72,
                alpha=0.82,
                zorder=3,
            )
            target_ax.scatter(
                [val],
                [yy],
                s=s_size,
                marker=s_marker,
                facecolor=s_color,
                edgecolor=INK_DARK,
                linewidth=0.60,
                zorder=5 if is_prove else 4,
            )

            # Value label placed cleanly beside error bar with comfortable marker clearance
            txt_str = "100" if val >= 99.95 else f"{val:.1f}"
            txt_col = PROVE_DARK if is_prove else INK_DARK
            if target_ax is ax_b1:
                tx = max(ci_hi, val + 1.1) + 1.15
                ha_val = "left"
            else:
                tx = min(ci_lo, val - 1.6) - 1.35
                ha_val = "right"

            t_obj = target_ax.text(
                tx,
                yy,
                txt_str,
                ha=ha_val,
                va="center",
                fontsize=6.3 if is_prove else 6.0,
                color=txt_col,
                fontweight="bold" if is_prove else "normal",
                zorder=6,
            )
            t_obj.set_path_effects(halo)

    # Configure broken axes (generous headroom for non-overlapping legend + 5% label)
    ax_b1.set_xlim(-1.2, 35.5)
    ax_b1.set_xticks([0, 10, 20, 30])
    ax_b1.set_ylim(-0.55, 4.65)
    ax_b1.set_yticks(np.arange(len(det_specs)))
    ax_b1.set_yticklabels([d[1] for d in det_specs])
    ax_b1.spines["right"].set_visible(False)
    ax_b1.grid(True, axis="x", linestyle=":", color=GRID_COLOR, alpha=0.72, linewidth=0.55)

    ax_b2.set_xlim(70.0, 103.5)
    ax_b2.set_xticks([80, 90, 100])
    ax_b2.spines["left"].set_visible(False)
    ax_b2.tick_params(axis="y", left=False, labelleft=False)
    ax_b2.grid(True, axis="x", linestyle=":", color=GRID_COLOR, alpha=0.72, linewidth=0.55)

    # Clean diagonal break slashes on bottom spine
    d_y = 0.028
    d_x1 = 0.016
    d_x2 = 0.022
    break_kw = dict(color=AXIS_EDGE, clip_on=False, linewidth=0.85, zorder=7)
    ax_b1.plot((1 - d_x1, 1 + d_x1), (-d_y, +d_y), transform=ax_b1.transAxes, **break_kw)
    ax_b2.plot((-d_x2, +d_x2), (-d_y, +d_y), transform=ax_b2.transAxes, **break_kw)

    # Pixel-exact alignment of panel (b) title and xlabel with panel (a)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_fig = fig.transFigure.inverted()

    title_a_bbox = ax_a.title.get_window_extent(renderer=renderer)
    title_y_fig = inv_fig.transform((0, title_a_bbox.y0))[1]
    xlabel_a_bbox = ax_a.xaxis.label.get_window_extent(renderer=renderer)
    xlabel_y_fig = inv_fig.transform((0, xlabel_a_bbox.y1))[1]

    pos_b1 = ax_b1.get_position()
    pos_b2 = ax_b2.get_position()
    b_mid_x = 0.5 * (pos_b1.x0 + pos_b2.x1)

    fig.text(
        b_mid_x,
        title_y_fig,
        "(b) False Positives on Human Drafts (N=240)",
        ha="center",
        va="bottom",
        fontsize=TITLE_FS,
        fontweight="bold",
        color=INK_DARK,
    )
    fig.text(
        b_mid_x,
        xlabel_y_fig,
        r"Human FPR at $\tau_{5\%}$ (%) [95% CI, broken axis]",
        ha="center",
        va="top",
        fontsize=LABEL_FS,
        color=INK_DARK,
    )

    # Clean marker-only legend centered inside top whitespace of panel (b)
    leg_handles = [
        Line2D(
            [0],
            [0],
            marker=s_marker,
            linestyle="none",
            markerfacecolor=s_color,
            markeredgecolor=INK_DARK,
            markeredgewidth=0.55,
            markersize=6.6 if s_marker == "*" else 4.6,
            label=s_label,
        )
        for s_label, s_color, s_marker, _, _, _ in series_specs
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(b_mid_x, pos_b1.y1 - 0.004),
        bbox_transform=fig.transFigure,
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor=GRID_COLOR,
        fontsize=LEGEND_FS - 0.2,
        columnspacing=0.95,
        handlelength=1.0,
        handletextpad=0.35,
        borderpad=0.26,
        labelspacing=0.26,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for out_stem in ("fig3_trilemma_and_twosided_opt", "fig3_trilemma_and_twosided"):
        fig.savefig(FIG_DIR / f"{out_stem}.pdf")
        fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=300)
    plt.close(fig)
    print("Saved fig3_trilemma_and_twosided.{pdf,png}")


def build_fig4(
    panel: Dict[str, Any],
    fid: Dict[str, Any],
) -> None:
    # Same canvas width (6.85 in) as Figure 3 so font sizes match 1:1 when scaled identically in LaTeX
    fig = plt.figure(figsize=(6.85, 2.24))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.00, 1.32], wspace=0.42)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ------------------------------------------------------------------
    # Panel (a): Shallow vs. Deep Training Pairs (retaining hatch encoding)
    # ------------------------------------------------------------------
    s_mix = "v1_mixed_ablation_sft"
    s_hi = "v1_econ_sft_only"

    mix_vals = [
        fid["econ_225"][s_mix]["slices"]["all"]["ncr"]["mean"] * 100,
        fid["econ_225"][s_mix]["slices"]["subset_G"]["ncr"]["mean"] * 100,
        panel["benchmarks"]["econ_225"]["systems"][s_mix]["subsets"]["G"]["detectors"][
            "indep_roberta_large"
        ]["cond_at_5pct_fpr"]["faithful_flip_rate"]["point"]
        * 100,
        panel["benchmarks"]["econ_225"]["systems"][s_mix]["subsets"]["G"]["detectors"][
            "indomain_roberta_large"
        ]["cond_at_5pct_fpr"]["faithful_flip_rate"]["point"]
        * 100,
    ]
    hi_vals = [
        fid["econ_225"][s_hi]["slices"]["all"]["ncr"]["mean"] * 100,
        fid["econ_225"][s_hi]["slices"]["subset_G"]["ncr"]["mean"] * 100,
        panel["benchmarks"]["econ_225"]["systems"][s_hi]["subsets"]["G"]["detectors"][
            "indep_roberta_large"
        ]["cond_at_5pct_fpr"]["faithful_flip_rate"]["point"]
        * 100,
        panel["benchmarks"]["econ_225"]["systems"][s_hi]["subsets"]["G"]["detectors"][
            "indomain_roberta_large"
        ]["cond_at_5pct_fpr"]["faithful_flip_rate"]["point"]
        * 100,
    ]

    m_labels = ["Edit\n(All)", "Edit\n(Gen.)", "Indep.\nPass", "Domain\nPass"]
    x_a = np.arange(len(m_labels))
    w_a = 0.32
    off_a = 0.185

    ax_a.bar(
        x_a - off_a,
        mix_vals,
        width=w_a,
        color=GRAY_HATCH_BG,
        edgecolor=GRAY_DARK,
        hatch="////",
        linewidth=0.65,
        label="50% Shallow Edits",
        zorder=3,
    )
    ax_a.bar(
        x_a + off_a,
        hi_vals,
        width=w_a,
        color=PROVE_TEAL,
        edgecolor=INK_DARK,
        linewidth=0.65,
        label="100% Restructured",
        zorder=3,
    )

    for i, (mv, hv) in enumerate(zip(mix_vals, hi_vals)):
        ax_a.text(
            i - off_a - 0.02,
            mv + 1.6,
            f"{mv:.1f}",
            ha="center",
            va="bottom",
            fontsize=ANNO_FS,
            color=GRAY_DARK,
        )
        ax_a.text(
            i + off_a + 0.02,
            hv + 1.6,
            f"{hv:.1f}",
            ha="center",
            va="bottom",
            fontsize=ANNO_BOLD_FS,
            color=PROVE_DARK,
            fontweight="bold",
        )

    ax_a.set_xlim(-0.56, 3.56)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(m_labels)
    ax_a.set_ylim(0, 88)
    ax_a.set_yticks([0, 20, 40, 60, 80])
    ax_a.set_ylabel("Percentage (%)", labelpad=4)
    ax_a.set_title("(a) Shallow vs. Restructured Training", pad=6)
    ax_a.grid(True, axis="y", linestyle=":", color=GRID_COLOR, alpha=0.72, linewidth=0.55)
    ax_a.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor=GRID_COLOR,
        fontsize=LEGEND_FS,
        handlelength=1.25,
        borderpad=0.30,
    )

    # ------------------------------------------------------------------
    # Panel (b): Binoculars Scores Forest Plot (highlighted tau & zones)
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
        r["ai_gen_text"]
        for r in md_rows
        if r.get("ai_gen_text") and "deepseek" in str(r.get("ai_gen_model", "")).lower()
    ]
    gm_orig = [
        r["ai_h2l_text"] for r in md_rows if "gemini" in str(r.get("ai_h2l_model", "")).lower()
    ] + [
        r["ai_gen_text"]
        for r in md_rows
        if r.get("ai_gen_text") and "gemini" in str(r.get("ai_gen_model", "")).lower()
    ]

    groups = [
        ("RAID AI", _raw_b([r["text"] for r in raid_rows if str(r["label"]).lower() != "human"]), GRAY_LIGHT),
        ("RAID Human", _raw_b([r["text"] for r in raid_rows if str(r["label"]).lower() == "human"]), GRAY_MID),
        ("Quant. Human", _raw_b([r["human_text"] for r in md_rows]), GRAY_DARK),
        ("DeepSeek AI", _raw_b(ds_orig), PROMPT_AMBER),
        ("LongCat AI", _raw_b([r["output_text"] for r in load_jsonl(MD_LONGCAT_GEN)]), PROMPT_ORANGE),
        ("Gemini AI", _raw_b(gm_orig), PROMPT_BURNT),
        ("Ours (Full)", _raw_b([r["output_text"] for r in load_jsonl(MD_THREE_TIER_GEN)]), PROVE_TEAL),
    ]

    y_b = np.arange(len(groups))

    # Distinct region tints for Flagged AI (< 0.9015) vs Judged Human (>= 0.9015)
    ax_b.axvspan(0.48, 0.9015, color=ALERT_TINT, alpha=0.58, zorder=0)
    ax_b.axvspan(0.9015, 1.36, color=PROVE_TINT, alpha=0.68, zorder=0)

    # Prominent official threshold vertical line
    ax_b.axvline(0.9015, color=ALERT_RED, linestyle="--", linewidth=1.60, zorder=2)

    # Prominent region header badges at top of panel
    ax_b.text(
        0.690,
        6.84,
        r"$\leftarrow$ Flagged AI",
        ha="center",
        va="center",
        fontsize=7.3,
        color="#991B1B",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#F87171", lw=0.72),
        zorder=5,
    )
    ax_b.text(
        1.132,
        6.84,
        r"Judged Human $\rightarrow$",
        ha="center",
        va="center",
        fontsize=7.3,
        color=PROVE_DARK,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#DCFCE7", ec="#34D399", lw=0.72),
        zorder=5,
    )

    # Prominent callout badge pointing directly to tau = 0.9015
    ax_b.annotate(
        "Official $\\tau$ = 0.9015",
        xy=(0.9015, 4.45),
        xytext=(0.862, 4.45),
        ha="right",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#DC2626", lw=0.75, alpha=0.98),
        arrowprops=dict(arrowstyle="-|>", color=ALERT_RED, lw=0.95, shrinkA=0, shrinkB=1.5),
        zorder=6,
    )

    # Domain shift divider with inline labels on the open left side
    ax_b.axhline(1.5, color=GRAY_MID, linestyle="--", linewidth=0.80, zorder=1)
    ax_b.text(
        0.500,
        1.68,
        "Quant. Scientific\n(AI Scored Higher)",
        ha="left",
        va="bottom",
        fontsize=6.3,
        color=GRAY_DARK,
        style="italic",
        zorder=3,
    )
    ax_b.text(
        0.500,
        1.30,
        "General (RAID)",
        ha="left",
        va="top",
        fontsize=6.3,
        color=GRAY_MID,
        style="italic",
        zorder=3,
    )

    for idx, (g_lbl, arr, col) in enumerate(groups):
        is_prove = g_lbl == "Ours (Full)"
        mean_v = float(arr.mean())
        std_v = float(arr.std(ddof=1))
        q25, q75 = np.percentile(arr, [25, 75])
        ax_b.plot(
            [mean_v - std_v, mean_v + std_v],
            [idx, idx],
            color=col,
            linewidth=1.35,
            alpha=0.78,
            zorder=3,
        )
        ax_b.plot(
            [q25, q75],
            [idx, idx],
            color=col,
            linewidth=3.8,
            solid_capstyle="round",
            alpha=0.95,
            zorder=4,
        )
        ax_b.scatter(
            [mean_v],
            [idx],
            s=36 if is_prove else 30,
            color="white",
            edgecolor=col,
            linewidth=1.65 if is_prove else 1.45,
            zorder=5,
        )
        ax_b.text(
            mean_v + std_v + 0.018,
            idx,
            f"{mean_v:.3f}",
            ha="left",
            va="center",
            fontsize=ANNO_BOLD_FS if is_prove else ANNO_FS,
            color=PROVE_DARK if is_prove else INK_DARK,
            fontweight="bold" if is_prove else "normal",
            zorder=5,
        )

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([g[0] for g in groups])
    for tick_lbl in ax_b.get_yticklabels():
        if tick_lbl.get_text() == "Ours (Full)":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(PROVE_DARK)

    ax_b.set_xlim(0.48, 1.36)
    ax_b.set_xticks([0.6, 0.8, 1.0, 1.2])
    ax_b.set_ylim(-0.60, 7.36)
    ax_b.set_xlabel(r"Binoculars $B(x)$ [mean, IQR, 1 SD]", labelpad=4)
    ax_b.set_title("(b) Binoculars Scores on Quantitative Prose", pad=6)
    ax_b.grid(True, axis="x", linestyle=":", color=GRID_COLOR, alpha=0.72, linewidth=0.55)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for out_stem in ("fig4_diagnostics_opt", "fig4_diagnostics"):
        fig.savefig(FIG_DIR / f"{out_stem}.pdf")
        fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=300)
    plt.close(fig)
    print("Saved fig4_diagnostics.{pdf,png}")


def main() -> None:
    setup_style()
    ann_main = json.loads(ANN_MAIN.read_text(encoding="utf-8"))
    ann_reval = json.loads(ANN_REVAL.read_text(encoding="utf-8"))
    panel = json.loads(PANEL_JSON.read_text(encoding="utf-8"))
    fid = json.loads(FID_JSON.read_text(encoding="utf-8"))
    build_fig3(ann_main, ann_reval, panel)
    build_fig4(panel, fid)


if __name__ == "__main__":
    main()
