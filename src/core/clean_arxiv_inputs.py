#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic upstream arXiv/EuropePMC markup cleaner (Step A).

Removes extraction artifacts (footnote markers, escaped markdown brackets, broken
inequality/approx tokens, raw Greek/exponent braces, raw BibTeX colon keys,
HTML sub/sup tags, markdown emphasis wrappers without touching significance
stars, European 0,xxx decimal typos, and XML-concatenated table dumps) while
strictly conserving every real numerical value, sign, significance star, and
substantive scholarly claim.

Outputs:
  - usability_v2/cleaned_465_inputs.json
  - usability_v2/upstream_clean_465_audit.md
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
EXP24 = ROOT / "data" / "results"
TT_GEN = EXP24 / "three_tier" / "generations"
OUT_DIR = EXP24 / "usability_v2"

GREEK_NAMES = (
    "alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|iota|"
    "kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|upsilon|phi|varphi|chi|psi|omega"
)


def _format_bibtex_key(match: re.Match[str], in_parens: bool) -> str:
    raw_author = match.group(1)
    year = match.group(2)
    if raw_author.lower().endswith("etal") and len(raw_author) > 4:
        surname = raw_author[:-4].capitalize()
        return f"{surname} et al., {year}" if in_parens else f"{surname} et al. ({year})"
    surname = raw_author.capitalize()
    return f"{surname}, {year}" if in_parens else f"{surname} ({year})"


def clean_scientific_paragraph(text: str) -> Tuple[str, List[str]]:
    """Deterministically clean extraction markup; return (cleaned_text, applied_rules)."""
    s = text
    applied: List[str] = []

    def apply(name: str, new_s: str) -> None:
        nonlocal s
        if new_s != s:
            applied.append(name)
            s = new_s

    # 1. Truncate XML-concatenated inline table dumps appended verbatim after "(Table N)."
    m_tbl = re.search(r"(\(Table\s+\d+\)\.)\s*Table\s+\d+[A-Z][a-z]+", s)
    if m_tbl:
        apply("concat_table_dump", s[: m_tbl.end(1)])

    # 2. Remove markdown/arXiv footnote markers [^8] and HTML footnote superscripts <sup>1</sup>
    apply("footnote_caret", re.sub(r"\s*\[\^\d+\]", "", s))
    apply("html_footnote_sup", re.sub(r"<sup>\s*\d+\s*</sup>", "", s))

    # 3. Clean HTML ordinal superscripts & chemical/variable subscripts (3<sup>rd</sup> -> 3rd, CO<sub>2</sub> -> CO2)
    apply("html_sub_sup", re.sub(r"</?(?:sub|sup|i|b|em|strong)>", "", s, flags=re.IGNORECASE))
    apply(
        "html_entities",
        s.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " "),
    )

    # 4. Unescape markdown/LaTeX escaped punctuation (\[80\] -> [80], \_ -> _, \% -> %)
    apply("escaped_brackets", s.replace(r"\[", "[").replace(r"\]", "]"))
    apply("escaped_underscore_pct", s.replace(r"\_", "_").replace(r"\%", "%").replace(r"\$", "$"))

    # 5. Fix broken inequality / approximation tokens (~eq, <=q, >=q)
    apply("tilde_eq", re.sub(r"\s*~eq\b", " ≈", s))
    apply("broken_leq", re.sub(r"\s*<=q\s*", " ≤ ", s))
    apply("broken_geq", re.sub(r"\s*>=q\s*", " ≥ ", s))

    # 6. Clean stray braces on Greek symbols and scientific exponents ({epsilon} -> epsilon, 5e-{3} -> 5e-3)
    apply(
        "brace_greek",
        re.sub(rf"\{{({GREEK_NAMES})\}}", r"\1", s, flags=re.IGNORECASE),
    )
    apply("brace_sci_exp", re.sub(r"(\d+(?:\.\d+)?[eE][+-]?)\{(\d+)\}", r"\1\2", s))

    # 7. Clean bare LaTeX \times outside $...$ (keep inline math intact)
    apply("bare_times", re.sub(r"(?<!\$)\\times\b", "×", s))

    # 8. Normalize raw BibTeX colon citation keys: (lyrio:2004) -> (Lyrio, 2004), weber:2005 -> Weber (2005)
    apply(
        "bibtex_colon_parens",
        re.sub(
            r"\(([A-Za-z]{3,}):(\d{4}[a-z]?)\)",
            lambda m: "(" + _format_bibtex_key(m, in_parens=True) + ")",
            s,
        ),
    )
    apply(
        "bibtex_colon_inline",
        re.sub(
            r"(?<![A-Za-z0-9_])([A-Za-z]{3,}):(\d{4}[a-z]?)(?![A-Za-z0-9_])",
            lambda m: _format_bibtex_key(m, in_parens=False),
            s,
        ),
    )

    # 9. Unwrap markdown bold/italic wrappers WITHOUT EVER touching significance stars (e.g. 0.011**, 0.004***)
    # Bold words or bold standalone volume/variable tokens not preceded by a decimal digit
    apply(
        "md_bold",
        re.sub(
            r"(?<![\d.])\*\*([A-Za-z][^*]{0,120}?[A-Za-z0-9]|[A-Za-z0-9]{1,8}|\?)\*\*(?!\*)",
            r"\1",
            s,
        ),
    )
    # Italic phrases starting with a letter and containing no digits directly before closing *
    apply(
        "md_italic",
        re.sub(
            r"(?<![A-Za-z0-9*])\*([A-Za-z][^*]{1,80}?[A-Za-z0-9_+-])\*(?![A-Za-z0-9*])",
            r"\1",
            s,
        ),
    )

    # 10. Fix unambiguous European leading-zero decimal comma typos (0,788 -> 0.788; never touches 1,000)
    apply("zero_comma_decimal", re.sub(r"(?<!\d)0,(\d{2,})(?!\d)", r"0.\1", s))

    # 11. Normalize accidental double spaces introduced by removals
    apply("whitespace_norm", re.sub(r" {2,}", " ", s).strip())
    apply("punct_space_fix", re.sub(r"\s+([.,;:])", r"\1", s))

    return s, applied


def run_unit_tests() -> None:
    cases = [
        # Must clean artifacts
        ("a very high risk premium[^8].", "a very high risk premium."),
        ("Hautsch and Huang \\[80\\] at p<=q b(t) and p>=q a(t).", "Hautsch and Huang [80] at p ≤ b(t) and p ≥ a(t)."),
        ("15/51 ~eq 29% and 5/21 ~eq 19%.", "15/51 ≈ 29% and 5/21 ≈ 19%."),
        ("PGD at {epsilon}=0.1 with 5e-{3} and 5e-{5}.", "PGD at epsilon=0.1 with 5e-3 and 5e-5."),
        ("choose any p>0,788 for *whatever w_+,w_- are*.", "choose any p>0.788 for whatever w_+,w_- are."),
        ("literature (lyrio:2004) and by bouchaudetal:2006 and weber:2005.", "literature (Lyrio, 2004) and by Bouchaud et al. (2006) and Weber (2005)."),
        ("CO<sub>2</sub> fell for 3<sup>rd</sup> group<sup>49</sup>.", "CO2 fell for 3rd group."),
        ("peak of 1.5 \\times 10^4 in **382**.", "peak of 1.5 × 10^4 in 382."),
        ("baseline (Table 7).Table 7Indices associated HR (95% CI)0.95", "baseline (Table 7)."),
        # Must NEVER touch significance stars, thousands commas, or negative signs
        ("effect increased (0.011**) and GDP (0.00002**) with -0.042*** across 32,000 firms.",
         "effect increased (0.011**) and GDP (0.00002**) with -0.042*** across 32,000 firms."),
    ]
    for raw, exp in cases:
        got, _ = clean_scientific_paragraph(raw)
        assert got == exp, f"Unit test failed:\n  RAW: {raw}\n  EXP: {exp}\n  GOT: {got}"
    print(f"[PASS] All {len(cases)} unit tests passed!")


def extract_numbers_and_stars(text: str) -> Tuple[List[str], int]:
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    stars = len(re.findall(r"\*{1,3}(?=\s|[.,;)\]]|$)", text))
    return nums, stars


def main() -> None:
    run_unit_tests()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_out: Dict[str, List[Dict[str, Any]]] = {}
    audit_lines: List[str] = [
        "# Step A: Deterministic Upstream Cleanup Audit (465 Test Inputs)",
        "",
    ]

    for pref, fn in [("econ", "econ_ours_three_tier.jsonl"), ("md", "md_ours_three_tier.jsonl")]:
        rows = [json.loads(ln) for ln in (TT_GEN / fn).read_text(encoding="utf-8").splitlines() if ln.strip()]
        cleaned_rows: List[Dict[str, Any]] = []
        n_changed = 0
        rule_counts: Dict[str, int] = {}
        star_mismatches = 0

        for r in rows:
            raw_t = r["input_text"]
            cln_t, rules = clean_scientific_paragraph(raw_t)
            changed = cln_t != raw_t
            if changed:
                n_changed += 1
                for rn in rules:
                    rule_counts[rn] = rule_counts.get(rn, 0) + 1
                _, raw_stars = extract_numbers_and_stars(raw_t)
                _, cln_stars = extract_numbers_and_stars(cln_t)
                if cln_stars < raw_stars and "md_italic" not in rules and "md_bold" not in rules:
                    star_mismatches += 1
            cleaned_rows.append(
                {
                    "eval_id": r["eval_id"],
                    "subset": "H2L" if r["eval_id"].endswith("_H2L") else "G",
                    "discipline": r.get("discipline", "econ_fin"),
                    "raw_input": raw_t,
                    "cleaned_input": cln_t,
                    "changed": changed,
                    "rules_applied": rules,
                }
            )
        all_out[pref] = cleaned_rows
        print(f"[{pref}] total={len(rows)} changed={n_changed} ({n_changed/len(rows)*100:.1f}%) star_mismatches={star_mismatches} rules={rule_counts}")

        audit_lines.append(f"## {pref.upper()} ({n_changed}/{len(rows)} paragraphs cleaned)")
        audit_lines.append(f"- Rule counts: `{json.dumps(rule_counts, ensure_ascii=False)}`")
        audit_lines.append("")
        for cr in cleaned_rows:
            if cr["changed"]:
                audit_lines.append(f"### `{cr['eval_id']}` — rules: `{', '.join(cr['rules_applied'])}`")
                audit_lines.append(f"- **RAW**: {cr['raw_input'][:300]}{'...' if len(cr['raw_input']) > 300 else ''}")
                audit_lines.append(f"- **CLN**: {cr['cleaned_input'][:300]}{'...' if len(cr['cleaned_input']) > 300 else ''}")
                audit_lines.append("")

    (OUT_DIR / "cleaned_465_inputs.json").write_text(
        json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUT_DIR / "upstream_clean_465_audit.md").write_text("\n".join(audit_lines), encoding="utf-8")
    print(f"[SAVED] {OUT_DIR / 'cleaned_465_inputs.json'}")
    print(f"[SAVED] {OUT_DIR / 'upstream_clean_465_audit.md'}")


if __name__ == "__main__":
    main()
