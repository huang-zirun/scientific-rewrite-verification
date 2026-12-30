#!/usr/bin/env python3
"""Export HTML/SVG paper figures to true vector PDFs via headless Google Chrome.

Matches exact ACL \textwidth (6.30 in = 453.6 pt) with zero white margins
so figures render at 1:1 native font scale without shrinking.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FIG_DIR = Path(__file__).resolve().parent

JOBS = [
    ("src_fig1_fidelity_illusion.html", "fig1_fidelity_illusion.pdf"),
    ("src_fig2_pipeline.html", "fig2_three_tier_pipeline.pdf"),
    ("src_fig5_qualitative_cases.html", "fig5_qualitative_cases.pdf"),
]


def export_one(html_name: str, pdf_name: str) -> None:
    html_path = FIG_DIR / html_name
    pdf_path = FIG_DIR / pdf_name
    if not html_path.exists():
        print(f"[SKIP] missing {html_path}")
        return
    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[ERR] {html_name}: {res.stderr}", file=sys.stderr)
        sys.exit(res.returncode)
    print(f"[OK] {html_name} -> {pdf_name} ({pdf_path.stat().st_size // 1024} KB)")


def main() -> None:
    targets = sys.argv[1:]
    jobs = JOBS
    if targets:
        jobs = [(h, p) for h, p in JOBS if h in targets or p in targets]
    for h, p in jobs:
        export_one(h, p)


if __name__ == "__main__":
    main()
