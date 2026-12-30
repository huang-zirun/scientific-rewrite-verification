#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Publication-grade ACL figure generator for Fig 3, Fig 4, and Appendix Binoculars Fig.

All figures are generated at exact 1:1 native ACL dimensions so LaTeX inserts them
without downscaling (zero font shrinking):
- Fig 3 (`fig3_trilemma_and_twosided.pdf`): 6.30 in (\textwidth) x 2.52 in
  (a) Blind Human Audit (4 shared systems, n=36): Faithful vs. Raw Usable with Wilson 95% CIs
  (b) Human-Source Detector Flag Rate (Four-Disc., n=240): unbroken 0-100% axis + 5% dev threshold
- Fig 4 (`fig4_diagnostics.pdf`): 3.05 in (\columnwidth) x 2.02 in
  Restructuring ablation (50% shallow 696 pairs vs. 100% restructured 834 pairs)
- Appendix Fig (`fig_app_binoculars.pdf`): 4.80 in x 2.38 in (inserted 1:1)
  Four-discipline Binoculars B(x) distribution vs. RAID with explicit mean/IQR/SD legend
"""
from __future__ import annotations

import math
from pathlib import Path
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path(__file__).resolve().parent

# Unified academic palette (colorblind- & grayscale-distinguishable via shape + fill + hue)
BLACK = "#000000"
INK_SUB = "#333333"
GRID = "#D8DDE6"
ROW_ALT = "#F6F8FA"

GREEN = "#137333"        # Ours (Full) / 100% Restructured
GREEN_LIGHT = "#E8F5EE"
GREEN_MID = "#2E9B5B"

RED = "#C62828"          # LongCat Prompt / RAID AI
RED_TINT = "#FDEEEE"

BLUE = "#1B76D2"         # Faithful metric / DeepSeek AI
INDIGO = "#483E8C"       # Gemini AI
TERRA = "#C2623A"        # Usable raw metric / DeepSeek Prompt / LongCat AI
SLATE = "#52606D"        # Unmodified Human / RAID Human
BAR_LIGHT = "#DCE3EC"    # 50% Shallow Edits


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return p * 100.0, max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "font.size": 8.0,
            "axes.titlesize": 8.8,
            "axes.titleweight": "bold",
            "axes.titlecolor": BLACK,
            "axes.labelsize": 8.1,
            "axes.labelcolor": BLACK,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.9,
            "xtick.color": BLACK,
            "ytick.color": BLACK,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": BLACK,
            "axes.linewidth": 0.85,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.pad_inches": 0.02,
        }
    )


def build_fig3() -> None:
    """Exact 1:1 ACL \\textwidth (6.30 in) two-panel main figure."""
    fig = plt.figure(figsize=(6.30, 2.74))
    gs = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.168, right=0.985, top=0.895, bottom=0.330,
        width_ratios=[0.96, 1.0], wspace=0.58,
    )

    # =========================================================================
    # Panel (a): Blind Human Audit across 4 shared systems (n=36), 0-100%
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])

    # Order bottom -> top so top rows are strongest systems
    systems_a = [
        ("Official HIP R3",      4,  0),
        ("Ours (No Critic)*",   27,  7),
        ("Ours (Full)*",        34, 18),
        ("DeepSeek Prompt",     36, 34),
    ]

    for yi in range(len(systems_a)):
        if yi % 2 == 1:
            ax_a.axhspan(yi - 0.44, yi + 0.44, color=ROW_ALT, zorder=0)
    # Subtle green highlight behind Ours (Full)
    ax_a.axhspan(2 - 0.44, 2 + 0.44, color=GREEN_LIGHT, alpha=0.72, zorder=0)

    off_f, off_u = 0.16, -0.16
    for yi, (name, kf, ku) in enumerate(systems_a):
        pf, lof, hif = wilson_ci(kf, 36)
        pu, lou, hiu = wilson_ci(ku, 36)

        # Faithful: solid blue circle
        ax_a.errorbar(
            pf, yi + off_f, xerr=[[pf - lof], [hif - pf]],
            fmt="none", ecolor=BLUE, elinewidth=1.2, capsize=2.2, zorder=3,
        )
        ax_a.scatter(
            [pf], [yi + off_f], s=44, marker="o",
            facecolor=BLUE, edgecolor=BLACK, linewidth=0.55, zorder=5,
        )

        # Usable (raw): open terracotta square (distinct shape & fill in grayscale)
        ax_a.errorbar(
            pu, yi + off_u, xerr=[[pu - lou], [hiu - pu]],
            fmt="none", ecolor=TERRA, elinewidth=1.2, capsize=2.2, zorder=3,
        )
        ax_a.scatter(
            [pu], [yi + off_u], s=40, marker="s",
            facecolor="white", edgecolor=TERRA, linewidth=1.35, zorder=5,
        )

        # Exact count annotations aligned cleanly in right gutter (zero whisker overlap)
        ax_a.text(
            106.0, yi + off_f, f"{kf}", ha="left", va="center",
            fontsize=7.6, color=BLUE, fontweight="bold" if name.startswith("Ours (Full)") else "normal",
            clip_on=False,
        )
        ax_a.text(
            106.0, yi + off_u, f"{ku}", ha="left", va="center",
            fontsize=7.6, color=TERRA, fontweight="bold" if name.startswith("Ours (Full)") else "normal",
            clip_on=False,
        )

    ax_a.text(104.5, 3.44, "of 36", ha="left", va="bottom", fontsize=7.3, color=INK_SUB, clip_on=False)

    ax_a.set_xlim(-6, 103)
    ax_a.set_ylim(-0.52, 3.55)
    ax_a.set_xticks([0, 20, 40, 60, 80, 100])
    ax_a.set_yticks(range(len(systems_a)))
    yt_a = ax_a.set_yticklabels([s[0] for s in systems_a], color=BLACK)
    yt_a[2].set_color(GREEN)
    yt_a[2].set_fontweight("bold")
    ax_a.set_xlabel("Blind Human Audit Rate (%) [95% CI]", labelpad=4)
    ax_a.set_title("(a) Blind Human Audit (n=36, *paired)", pad=9, fontsize=8.1, x=0.45)
    ax_a.grid(True, axis="x", linestyle="--", color=GRID, linewidth=0.55, zorder=0)

    # Panel (a) legend centered underneath ax_a
    handles_a = [
        plt.Line2D([0], [0], marker="o", color=BLUE, markerfacecolor=BLUE,
                   markeredgecolor=BLACK, markeredgewidth=0.55, markersize=5.6, lw=1.1, label="Faithful"),
        plt.Line2D([0], [0], marker="s", color=TERRA, markerfacecolor="white",
                   markeredgecolor=TERRA, markeredgewidth=1.3, markersize=5.4, lw=1.1, label="Usable (raw)"),
    ]
    a_pos = ax_a.get_position()
    leg_a = fig.legend(
        handles=handles_a, loc="lower center",
        bbox_to_anchor=(0.5 * (a_pos.x0 + a_pos.x1) + 0.015, 0.045),
        ncol=2, frameon=True, facecolor="#F9FAFB", edgecolor="#B8C2CC",
        columnspacing=1.0, handletextpad=0.35, handlelength=1.2, borderpad=0.28, fontsize=7.5,
    )
    leg_a.get_frame().set_linewidth(0.6)

    # =========================================================================
    # Panel (b): Human-Source Detector Flag Rate (Four-Disc., n=240), unbroken 0-100%
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])

    det_names = ["Desklib", "Indep. RoB.", "Retr. RoB.", "Dom. RoB."]
    # Exact counts out of 240 from panel_metrics_full_m4.json (unified M4 checkpoints)
    fpr_counts = {
        "Unmodified Human": [6, 17, 12, 20],
        "Ours (Full)":      [8, 4, 5, 6],
        "DeepSeek Prompt":  [19, 220, 208, 221],
        "LongCat Prompt":   [54, 240, 235, 236],
    }
    sys_style = [
        ("Ours (Full)",      GREEN, "*",  0.30, 74),
        ("Unmodified Human", SLATE, "o",  0.10, 30),
        ("DeepSeek Prompt",  TERRA, "D", -0.10, 28),
        ("LongCat Prompt",   RED,   "s", -0.30, 28),
    ]

    for yi in range(len(det_names)):
        if yi % 2 == 1:
            ax_b.axhspan(yi - 0.44, yi + 0.44, color=ROW_ALT, zorder=0)

    ax_b.axvspan(0, 5.0, color=GREEN_LIGHT, alpha=0.85, zorder=1)
    ax_b.axvline(5.0, color=GREEN, linestyle="--", linewidth=0.95, zorder=2)
    ax_b.text(7.2, 3.46, "Nominal\n5% FPR", ha="left", va="top",
              fontsize=7.4, color=GREEN, linespacing=1.08, zorder=4)

    for s_name, col, mk, y_off, msz in sys_style:
        for di, k in enumerate(fpr_counts[s_name]):
            pt, lo, hi = wilson_ci(k, 240)
            yy = di + y_off
            ax_b.errorbar(
                pt, yy, xerr=[[pt - lo], [hi - pt]],
                fmt="none", ecolor=col, elinewidth=1.05, capsize=1.9, alpha=0.9, zorder=3,
            )
            ec = BLACK if s_name == "Ours (Full)" else "white"
            lw = 0.55 if s_name == "Ours (Full)" else 0.55
            ax_b.scatter(
                [pt], [yy], s=msz, marker=mk, facecolor=col, edgecolor=ec,
                linewidth=lw, zorder=6 if s_name == "Ours (Full)" else 4,
            )
            # Clean direct value tags for Ours (Full) in open whitespace
            if s_name == "Ours (Full)":
                tx = hi + 2.4 if di != 3 else hi + 2.4
                if di == 3:
                    # place slightly right of "5% dev" label? No, place at x=12, y=3.24? Wait: "5% dev" is at x=7.2..30, y=3.46..2.85!
                    # Better: put "5% dev threshold" at bottom-middle or x=7.2, y=2.55? Let's place "5% dev" cleanly at top x=42 with arrow or x=7.2 y=3.55 above!
                    pass

    # Move "5% dev threshold" label cleanly above the top row so zero collision with Dom. RoB. 2.5% tag
    ax_b.texts[-1].remove()
    ax_b.annotate(
        "Nominal 5% FPR",
        xy=(5.0, 3.58), xytext=(22.0, 3.60),
        ha="left", va="center", fontsize=7.3, color=GREEN,
        arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=0.8, shrinkA=1, shrinkB=1),
        zorder=5,
    )

    # Add crisp direct percentage labels for Ours (Full) on all four detectors in open whitespace
    ours_vals = [3.3, 1.7, 2.1, 2.5]
    for di, val in enumerate(ours_vals):
        pt, lo, hi = wilson_ci(fpr_counts["Ours (Full)"][di], 240)
        ax_b.text(max(hi + 3.0, 12.5), di + 0.30, f"{val:.1f}%",
                  ha="left", va="center", fontsize=7.2, color=GREEN, fontweight="bold", zorder=6)

    ax_b.set_xlim(-4, 104)
    ax_b.set_ylim(-0.52, 3.78)
    ax_b.set_xticks([0, 20, 40, 60, 80, 100])
    ax_b.set_yticks(range(len(det_names)))
    ax_b.set_yticklabels(det_names, color=BLACK)
    ax_b.set_xlabel("Human-Source Flag Rate (%) [95% CI]", labelpad=4)
    ax_b.set_title("(b) Human Flag Rate (Four-Disc., n=240)", pad=7, fontsize=8.1)
    ax_b.grid(True, axis="x", linestyle="--", color=GRID, linewidth=0.55, zorder=0)

    # Panel (b) compact 2x2 legend centered underneath ax_b
    handles_b = [
        plt.Line2D(
            [0], [0], marker=mk, color="none",
            markerfacecolor=col,
            markeredgecolor=BLACK if nm == "Ours (Full)" else col,
            markeredgewidth=0.55 if nm == "Ours (Full)" else 0.4,
            markersize=7.6 if nm == "Ours (Full)" else 5.0,
            label=nm,
        )
        for nm, col, mk, _, _ in sys_style
    ]
    b_pos = ax_b.get_position()
    leg_b = fig.legend(
        handles=handles_b, loc="lower center",
        bbox_to_anchor=(0.5 * (b_pos.x0 + b_pos.x1) - 0.010, 0.012),
        ncol=2, frameon=True, facecolor="#F9FAFB", edgecolor="#B8C2CC",
        columnspacing=0.80, handletextpad=0.25, handlelength=1.0, borderpad=0.24, fontsize=7.35,
    )
    leg_b.get_frame().set_linewidth(0.6)

    fig.savefig(FIG_DIR / "fig3_trilemma_and_twosided.pdf")
    plt.close(fig)
    print("Saved fig3_trilemma_and_twosided.pdf")


def build_fig4_single_col() -> None:
    """Exact 1:1 ACL \\columnwidth (3.05 in) single-column restructuring ablation figure."""
    fig, ax = plt.subplots(figsize=(3.05, 2.08))
    fig.subplots_adjust(left=0.168, right=0.980, top=0.875, bottom=0.235)

    labels = [
        "Edit Rate\n(Gen.)",
        "Indep. P@5\n(Gen.)",
        "Domain P@5\n(Gen.)",
    ]
    shallow = [7.7, 2.8, 31.6]
    restruct = [22.6, 23.9, 68.4]

    x = np.arange(len(labels))
    w = 0.34
    ax.bar(
        x - w / 2 - 0.015, shallow, width=w,
        color=BAR_LIGHT, edgecolor=BLACK, linewidth=0.65,
        label="50% Shallow (696)", zorder=3,
    )
    ax.bar(
        x + w / 2 + 0.015, restruct, width=w,
        color=GREEN, edgecolor=BLACK, linewidth=0.65,
        label="100% Restruct. (834)", zorder=3,
    )

    for i, (sv, rv) in enumerate(zip(shallow, restruct)):
        ax.text(i - w / 2 - 0.015, sv + 1.8, f"{sv:.1f}", ha="center", va="bottom",
                fontsize=7.8, color=INK_SUB)
        ax.text(i + w / 2 + 0.015, rv + 1.8, f"{rv:.1f}", ha="center", va="bottom",
                fontsize=7.9, color=GREEN, fontweight="bold")

    ax.text(
        2 + w / 2 + 0.015, 87.5, "+36.8 pp",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color=GREEN,
        bbox=dict(boxstyle="square,pad=0.18", fc=GREEN_LIGHT, ec=GREEN_MID, lw=0.65),
        zorder=5,
    )

    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=BLACK, fontsize=7.7, linespacing=1.12)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Percentage (%)", labelpad=3)
    ax.set_title("Shallow (696) vs. Restruct. (834)", pad=6, fontsize=8.4)
    ax.grid(True, axis="y", linestyle="--", color=GRID, linewidth=0.55, zorder=0)
    leg = ax.legend(
        loc="upper left", frameon=True, facecolor="white", edgecolor="#B8C2CC",
        fontsize=7.3, handlelength=1.0, borderpad=0.25,
    )
    leg.get_frame().set_linewidth(0.6)

    fig.savefig(FIG_DIR / "fig4_diagnostics.pdf")
    plt.close(fig)
    print("Saved fig4_diagnostics.pdf (single-column)")


def build_fig_app_binoculars() -> None:
    """Appendix Binoculars domain-shift figure (4.80 in native 1:1 width, all fonts >= 7.8pt)."""
    fig, ax = plt.subplots(figsize=(4.80, 2.48))
    fig.subplots_adjust(left=0.295, right=0.975, top=0.880, bottom=0.285)

    groups = [
        ("RAID AI (n=100)",          0.600, 0.5696, 0.6310, 0.5813, 0.6227, RED),
        ("RAID Human (n=100)",       0.989, 0.9509, 1.0267, 0.9607, 1.0205, SLATE),
        ("Quant. Human (n=240)",     0.997, 0.9407, 1.0537, 0.9633, 1.0337, BLACK),
        ("DeepSeek Drafts (n=190)",  1.008, 0.9582, 1.0570, 0.9772, 1.0427, BLUE),
        ("LongCat Prompt (n=240)",   1.060, 1.0058, 1.1133, 1.0222, 1.0979, TERRA),
        ("Gemini Drafts (n=50)",     1.076, 1.0186, 1.1331, 1.0390, 1.1177, INDIGO),
        ("Ours (Full) (n=240)",      0.995, 0.9375, 1.0516, 0.9527, 1.0347, GREEN),
    ]

    ax.axvspan(0.50, 0.9015, color=RED_TINT, alpha=0.68, zorder=0)
    ax.axvspan(0.9015, 1.28, color="#F7F9FB", alpha=0.68, zorder=0)
    ax.axvline(0.9015, color=RED, linestyle="--", linewidth=1.0, zorder=1)

    ax.text(0.885, 4.95, "General-domain ref.\n$\\tau=0.9015$ (Hans+24)", ha="right", va="center",
            fontsize=7.5, color=RED, linespacing=1.18)
    ax.text(0.70, 6.68, r"$\leftarrow$ Lower $B(x)$ (AI-like)", ha="center", va="center",
            fontsize=7.7, color=RED, fontweight="bold")
    ax.text(1.09, 6.68, r"Higher $B(x)$ (Human-like) $\rightarrow$", ha="center", va="center",
            fontsize=7.7, color=GREEN, fontweight="bold")

    ax.axhline(1.5, color="#9AA5B1", linestyle="--", linewidth=0.8, zorder=1)
    ax.text(0.515, 1.72, "Four-Disc. Quant.\n(Frontier LLMs > human)", ha="left", va="bottom",
            fontsize=7.5, color=INK_SUB, style="italic", linespacing=1.15)
    ax.text(0.515, 1.26, "General (RAID)", ha="left", va="top",
            fontsize=7.5, color=INK_SUB, style="italic")

    for idx, (name, mean_v, sd_lo, sd_hi, q25, q75, col) in enumerate(groups):
        is_ours = name.startswith("Ours (Full)")
        ax.plot([sd_lo, sd_hi], [idx, idx], color=col, linewidth=1.35, alpha=0.75, zorder=2)
        ax.plot([q25, q75], [idx, idx], color=col, linewidth=4.2, solid_capstyle="butt", alpha=0.95, zorder=3)
        ax.scatter([mean_v], [idx], s=38 if is_ours else 28, facecolor="white", edgecolor=col, linewidth=1.6, zorder=4)
        ax.text(
            sd_hi + 0.015, idx, f"{mean_v:.3f}", ha="left", va="center",
            fontsize=7.8, color=GREEN if is_ours else BLACK,
            fontweight="bold" if is_ours else "normal",
        )

    ax.set_yticks(range(len(groups)))
    yt = ax.set_yticklabels([g[0] for g in groups], color=BLACK, fontsize=7.9)
    yt[-1].set_color(GREEN)
    yt[-1].set_fontweight("bold")
    ax.set_xlim(0.50, 1.28)
    ax.set_xticks([0.6, 0.8, 1.0, 1.2])
    ax.set_ylim(-0.62, 7.15)
    ax.set_xlabel(r"Binoculars Score $B(x)$ (higher = more human-like)", labelpad=4)
    ax.set_title("Four-Discipline Binoculars Distribution vs. RAID", pad=6)
    ax.grid(True, axis="x", linestyle="--", color=GRID, linewidth=0.55, zorder=0)

    # Explicit bar/line/marker legend
    leg_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
                   markeredgecolor=BLACK, markeredgewidth=1.5, markersize=5.5, label="Mean"),
        plt.Line2D([0], [0], color=BLACK, lw=4.2, solid_capstyle="butt", label="IQR (25th–75th)"),
        plt.Line2D([0], [0], color=BLACK, lw=1.35, alpha=0.75, label=r"$\pm$1 SD"),
    ]
    leg = fig.legend(
        handles=leg_handles, loc="lower center", bbox_to_anchor=(0.60, 0.012),
        ncol=3, frameon=True, facecolor="#F9FAFB", edgecolor="#B8C2CC",
        columnspacing=1.1, handletextpad=0.35, handlelength=1.4, borderpad=0.25, fontsize=7.6,
    )
    leg.get_frame().set_linewidth(0.6)

    fig.savefig(FIG_DIR / "fig_app_binoculars.pdf")
    plt.close(fig)
    print("Saved fig_app_binoculars.pdf")


if __name__ == "__main__":
    setup_style()
    build_fig3()
    build_fig4_single_col()
    build_fig_app_binoculars()
