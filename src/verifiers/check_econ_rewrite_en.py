#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Deterministic Fidelity & Anti-Cliché Inspector for Quantitative Academic Rewrites
Across Economics/Finance, Computer Science/AI, Clinical Biomedicine, and Statistics/Engineering
(`check_econ_rewrite_en.py`).

Zero external network or third-party package dependencies (pure Python 3 stdlib).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_UNICODE_MINUS_RE = re.compile(r"[\u2212\u2013](?=\s*(?:\d|\.\d))")

_LATEX_CITE_RE = re.compile(r"\\cite[a-zA-Z]*\*?\{([^}]+)\}")
_PAREN_CITE_BLOCK_RE = re.compile(
    r"\(([^()]*?\b(?:18|19|20)\d{2}[a-z]?\b[^()]*)\)"
)
_AUTHOR_YEAR_PAIR_RE = re.compile(
    r"([A-Z][A-Za-z'`\-]+(?:\s+(?:and|&)\s+[A-Z][A-Za-z'`\-]+|\s+et\s+al\.)?)"
    r"[\s,]*\(?((?:18|19|20)\d{2}[a-z]?)\)?"
)
_BRACKET_CITE_RE = re.compile(r"\[(\d+(?:\s*[,–\-]\s*\d+)*)\]")

_LOCATOR_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("table", re.compile(r"\bTables?\s+([IVXLCDM]+|\d+[A-Za-z]?)\b", re.IGNORECASE)),
    (
        "column_range",
        re.compile(
            r"\b(?:Columns?|Cols?\.?)\s*\(?(\d+)\)?\s*(?:to|through|[–\-—])\s*\(?(\d+)\)?",
            re.IGNORECASE,
        ),
    ),
    (
        "column",
        re.compile(r"\b(?:Columns?|Cols?\.?)\s*\(?(\d+[A-Za-z]?)\)?", re.IGNORECASE),
    ),
    ("panel", re.compile(r"\bPanels?\s+([A-Z])\b")),
    (
        "equation",
        re.compile(
            r"\b(?:Equations?|Eqs?\.?)\s*\(?(\d+[A-Za-z]?)\)?", re.IGNORECASE
        ),
    ),
    (
        "figure",
        re.compile(
            r"\b(?:Figures?|Figs?\.?)\s*\(?(\d+[A-Za-z]?)\)?", re.IGNORECASE
        ),
    ),
    ("model", re.compile(r"\bModels?\s*\(?(\d+[A-Za-z]?)\)?", re.IGNORECASE)),
    (
        "hypothesis",
        re.compile(r"\b(?:Hypothes[ie]s\s+(\d+[a-z]?)|H(\d+[a-z]?))\b"),
    ),
    ("appendix", re.compile(r"\bAppendix\s+([A-Z]\d*|\d+)\b", re.IGNORECASE)),
)

_STAR_RE = re.compile(r"(?:(?<=\d)|(?<=\)))\s*(\*{1,3})(?!\*)")

_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_\\])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[+-]?\d+)?|[+-]?\.\d+(?:e[+-]?\d+)?)"
    r"(?:\s*(%|bps|basis\s+points|percentage\s+points))?",
    re.IGNORECASE,
)

_INLINE_MATH_RE = re.compile(r"\$([^$]+)\$")
_ECONOMETRIC_ESTIMATORS = {
    "ols", "2sls", "tsls", "iv", "did", "ddd", "rdd", "gmm", "psm",
    "ppml", "heckman", "probit", "logit", "tobit", "poisson", "fama-macbeth",
    "twfe", "event-study", "anova", "cox", "kaplan-meier", "wilcoxon",
}
_ACRONYM_STOPWORDS = {"AI", "II", "III", "IV", "US", "UK", "EU"}
_ACRONYM_RE = re.compile(r"\b([A-Z]{2,6}(?:-[A-Z0-9]{1,4})?)\b")

_CRITICAL_POLARITY_TERMS_RE = re.compile(
    r"\b(non-[a-zA-Z0-9-]+|untreated|unconditional|unsupervised|zero-shot|placebo|"
    r"insignificant|statistically\s+insignificant|no\s+significant|"
    r"excluding|exclude[sd]?|no\s+evidence)\b",
    re.IGNORECASE,
)

_POS_DIRECTION_RE = re.compile(
    r"\b(positive|positively|increase[sd]?|increasing|raise[sd]?|raising|"
    r"enhance[sd]?|enhancing|boost[sed]*|improve[sd]?|improving|"
    r"strengthen[sed]*|amplify|amplifies|amplified)\b",
    re.IGNORECASE,
)
_NEG_DIRECTION_RE = re.compile(
    r"\b(negative|negatively|decrease[sd]?|decreasing|reduce[sd]?|reducing|"
    r"reduction|decline[sd]?|declining|drop[sed]*|curb[sed]*|dampen[sed]*|"
    r"suppress(?:es|ed|ing)?|mitigate[sd]?|mitigating|alleviate[sd]?)\b",
    re.IGNORECASE,
)
_NEGATION_PREFIX_RE = re.compile(
    r"\b(not|no|never|neither|fail[sed]*\s+to|without)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)

_CORRELATIONAL_RE = re.compile(
    r"\b(associated\s+with|correlate[sd]?\s+with|correlation\s+between|"
    r"co-move[sd]?\s+with|positively\s+related\s+to|negatively\s+related\s+to|"
    r"link(?:ed)?\s+to)\b",
    re.IGNORECASE,
)
_CAUSAL_CLAIM_RE = re.compile(
    r"\b(cause[sd]?|causing|causal\s+(?:effect|impact|link)|"
    r"drive[sn]?|drove|driven\s+by|lead[s]?\s+to|led\s+to|"
    r"induce[sd]?|inducing|trigger[sed]*)\b",
    re.IGNORECASE,
)

_AI_CLICHE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("delve_into", re.compile(r"\bdelv(?:e|es|ed|ing)(?:\s+into)?\b", re.IGNORECASE)),
    ("underscores", re.compile(r"\bunderscor(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("pivotal", re.compile(r"\bpivotal\b", re.IGNORECASE)),
    ("testament_to", re.compile(r"\btestament\s+to\b", re.IGNORECASE)),
    ("tapestry", re.compile(r"\btapestry\b", re.IGNORECASE)),
    ("multifaceted", re.compile(r"\bmultifaceted\b", re.IGNORECASE)),
    ("realm_of", re.compile(r"\brealm\s+of\b", re.IGNORECASE)),
    ("ever_evolving", re.compile(r"\bever-evolving\b", re.IGNORECASE)),
    ("shed_light_on", re.compile(r"\bshed(?:s|ding)?\s+light\s+on\b", re.IGNORECASE)),
    ("garnered_attention", re.compile(r"\bgarner(?:s|ed|ing)?\s+(?:significant|considerable|widespread)\s+attention\b", re.IGNORECASE)),
    ("worth_noting", re.compile(r"\bit\s+is\s+(?:worth\s+noting|important\s+to\s+note|crucial\s+to\s+note)\s+that\b", re.IGNORECASE)),
    ("not_only_but_also", re.compile(r"\bnot\s+only\b[^.!?;]{1,120}\bbut\s+(?:also\b)?", re.IGNORECASE)),
    ("dangling_participial_cliche", re.compile(r",\s*(?:thereby\s+)?(?:highlighting|underscoring|showcasing|emphasizing|illuminating)\b", re.IGNORECASE)),
)


def _normalize_number_str(raw_num: str, unit: str = "") -> Tuple[str, bool]:
    s = raw_num.strip().replace(",", "")
    is_neg = s.startswith("-")
    sign = "-" if is_neg else ""
    body = s.lstrip("+-")
    if body.startswith("."):
        body = "0" + body
    if "." in body:
        int_part, dec_part = body.split(".", 1)
        int_part = int_part.lstrip("0") or "0"
        normalized_body = f"{int_part}.{dec_part}"
    else:
        normalized_body = body.lstrip("0") or "0"
    norm_unit = re.sub(r"\s+", " ", (unit or "").strip().lower())
    if norm_unit == "basis points":
        norm_unit = "bps"
    return f"{sign}{normalized_body}{norm_unit}", is_neg


def extract_citations(text: str) -> Counter[str]:
    cites: Counter[str] = Counter()
    for m in _LATEX_CITE_RE.finditer(text):
        for key in m.group(1).split(","):
            k = key.strip()
            if k:
                cites[f"latex:{k}"] += 1
    masked = _LATEX_CITE_RE.sub(" ", text)

    def _norm_author_year(author_raw: str, year_raw: str) -> str:
        surname = author_raw.strip().split()[0].lower().strip(",.;:")
        et_al = "etal" if "et al" in author_raw.lower() else ""
        return f"{surname}{et_al}:{year_raw.lower()}"

    spans_to_blank: List[Tuple[int, int]] = []
    for pm in _PAREN_CITE_BLOCK_RE.finditer(masked):
        block = pm.group(1)
        found_in_block = False
        for am in _AUTHOR_YEAR_PAIR_RE.finditer(block):
            cites[_norm_author_year(am.group(1), am.group(2))] += 1
            found_in_block = True
        if found_in_block:
            spans_to_blank.append(pm.span())

    chars = list(masked)
    for s, e in spans_to_blank:
        for idx in range(s, e):
            chars[idx] = " "
    rem = "".join(chars)

    for am in _AUTHOR_YEAR_PAIR_RE.finditer(rem):
        if "(" in am.group(0):
            cites[_norm_author_year(am.group(1), am.group(2))] += 1

    for bm in _BRACKET_CITE_RE.finditer(rem):
        norm_ref = re.sub(r"\s+", "", bm.group(1))
        cites[f"ref:[{norm_ref}]"] += 1
    return cites


def extract_locators(text: str) -> Counter[str]:
    locs: Counter[str] = Counter()
    work = text
    for label, pat in _LOCATOR_PATTERNS:
        if label == "column_range":
            for m in pat.finditer(work):
                locs[f"column_range:{m.group(1)}-{m.group(2)}"] += 1
            work = pat.sub(" ", work)
        elif label == "hypothesis":
            for m in pat.finditer(work):
                h_id = (m.group(1) or m.group(2) or "").lower()
                locs[f"hypothesis:{h_id}"] += 1
        else:
            for m in pat.finditer(work):
                locs[f"{label}:{m.group(1).lower()}"] += 1
    return locs


def extract_numbers_and_signs(text: str) -> Tuple[Counter[str], Counter[str]]:
    norm_text = _UNICODE_MINUS_RE.sub("-", text)
    masked = _LATEX_CITE_RE.sub(" ", norm_text)
    masked = _INLINE_MATH_RE.sub(lambda m: " " + m.group(1) + " ", masked)
    masked = _BRACKET_CITE_RE.sub(" ", masked)
    for pm in _PAREN_CITE_BLOCK_RE.finditer(masked):
        if _AUTHOR_YEAR_PAIR_RE.search(pm.group(1)):
            s, e = pm.span()
            masked = masked[:s] + (" " * (e - s)) + masked[e:]
    masked = _AUTHOR_YEAR_PAIR_RE.sub(
        lambda m: " " if "(" in m.group(0) else m.group(0), masked
    )
    for _, pat in _LOCATOR_PATTERNS:
        masked = pat.sub(" ", masked)

    numbers: Counter[str] = Counter()
    negatives: Counter[str] = Counter()
    for m in _NUMBER_RE.finditer(masked):
        raw_num, raw_unit = m.group(1), m.group(2) or ""
        norm_tok, is_neg = _normalize_number_str(raw_num, raw_unit)
        numbers[norm_tok] += 1
        if is_neg:
            negatives[norm_tok] += 1
    return numbers, negatives


def extract_significance_stars(text: str) -> Counter[str]:
    stars: Counter[str] = Counter()
    for m in _STAR_RE.finditer(text):
        stars[m.group(1)] += 1
    return stars


def extract_polarity_qualifiers(text: str) -> Counter[str]:
    pols: Counter[str] = Counter()
    for m in _CRITICAL_POLARITY_TERMS_RE.finditer(text):
        tok = re.sub(r"\s+", " ", m.group(0).strip().lower())
        if tok.startswith("exclude"):
            tok = "exclude_scope"
        elif "insignificant" in tok:
            tok = "insignificant"
        pols[tok] += 1
    return pols


def extract_econometric_anchors(text: str) -> Tuple[Counter[str], Counter[str]]:
    math_exprs: Counter[str] = Counter()
    for m in _INLINE_MATH_RE.finditer(text):
        cleaned = re.sub(r"\s+", "", m.group(1))
        if cleaned:
            math_exprs[cleaned] += 1

    terms: Counter[str] = Counter()
    lower_words = re.findall(r"\b[a-z0-9\-]+\b", text.lower())
    for w in lower_words:
        if w in _ECONOMETRIC_ESTIMATORS:
            terms[f"est:{w}"] += 1

    for m in _ACRONYM_RE.finditer(text):
        acr = m.group(1)
        if acr not in _ACRONYM_STOPWORDS and acr.lower() not in _ECONOMETRIC_ESTIMATORS:
            terms[f"acr:{acr}"] += 1
    return math_exprs, terms


def _net_directional_sign(text: str) -> Tuple[int, int]:
    pos_count = 0
    neg_count = 0
    for m in _POS_DIRECTION_RE.finditer(text):
        prefix = text[max(0, m.start() - 35) : m.start()]
        if _NEGATION_PREFIX_RE.search(prefix):
            neg_count += 1
        else:
            pos_count += 1
    for m in _NEG_DIRECTION_RE.finditer(text):
        prefix = text[max(0, m.start() - 35) : m.start()]
        if _NEGATION_PREFIX_RE.search(prefix):
            pos_count += 1
        else:
            neg_count += 1
    return pos_count, neg_count


def detect_ai_cliches(text: str) -> List[Dict[str, str]]:
    hits: List[Dict[str, str]] = []
    for rule_name, pat in _AI_CLICHE_PATTERNS:
        for m in pat.finditer(text):
            hits.append({"rule": rule_name, "match": m.group(0)})
    return hits


def _diff_counters(orig: Counter[str], cand: Counter[str]) -> Dict[str, Dict[str, int]]:
    return {
        "missing": dict(orig - cand),
        "added": dict(cand - orig),
    }


@dataclass
class EconAuditResult:
    passed: bool
    zero_factual_corruption: bool
    zero_ai_cliches: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    cliche_hits: List[Dict[str, str]] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)


def audit_econ_rewrite(
    orig_text: str,
    rewritten_text: str,
    forbid_ai_cliches: bool = False,
    strict_acronyms: bool = True,
) -> EconAuditResult:
    errors: List[str] = []
    warnings: List[str] = []

    if re.search(r"[\u4e00-\u9fff]", rewritten_text):
        errors.append("CJK character leakage detected in English output.")
    if "<source_text>" in rewritten_text or "<target_text>" in rewritten_text:
        errors.append("Prompt XML tag leakage detected.")

    orig_nums, orig_negs = extract_numbers_and_signs(orig_text)
    cand_nums, cand_negs = extract_numbers_and_signs(rewritten_text)
    num_diff = _diff_counters(orig_nums, cand_nums)
    neg_diff = _diff_counters(orig_negs, cand_negs)
    if num_diff["missing"] or num_diff["added"]:
        errors.append(f"Numeric drift detected: missing={num_diff['missing']}, added={num_diff['added']}")
    if neg_diff["missing"] or neg_diff["added"]:
        errors.append(f"Negative sign corruption: missing={neg_diff['missing']}, added={neg_diff['added']}")

    orig_stars = extract_significance_stars(orig_text)
    cand_stars = extract_significance_stars(rewritten_text)
    star_diff = _diff_counters(orig_stars, cand_stars)
    if star_diff["missing"] or star_diff["added"]:
        errors.append(f"Significance star mismatch: missing={star_diff['missing']}, added={star_diff['added']}")

    orig_locs = extract_locators(orig_text)
    cand_locs = extract_locators(rewritten_text)
    loc_diff = _diff_counters(orig_locs, cand_locs)
    if loc_diff["missing"] or loc_diff["added"]:
        errors.append(f"Table/Column/Equation locator drift: missing={loc_diff['missing']}, added={loc_diff['added']}")

    orig_cites = extract_citations(orig_text)
    cand_cites = extract_citations(rewritten_text)
    cite_diff = _diff_counters(orig_cites, cand_cites)
    if cite_diff["missing"] or cite_diff["added"]:
        errors.append(f"Citation mismatch: missing={cite_diff['missing']}, added={cite_diff['added']}")

    orig_pol = extract_polarity_qualifiers(orig_text)
    cand_pol = extract_polarity_qualifiers(rewritten_text)
    pol_diff = _diff_counters(orig_pol, cand_pol)
    if pol_diff["missing"]:
        errors.append(f"Scope/polarity qualifier dropped: missing={pol_diff['missing']}")

    orig_math, orig_terms = extract_econometric_anchors(orig_text)
    cand_math, cand_terms = extract_econometric_anchors(rewritten_text)
    math_diff = _diff_counters(orig_math, cand_math)
    if math_diff["missing"] or math_diff["added"]:
        errors.append(f"Inline LaTeX math altered: missing={math_diff['missing']}, added={math_diff['added']}")
    term_diff = _diff_counters(orig_terms, cand_terms)
    if term_diff["missing"]:
        if strict_acronyms:
            errors.append(f"Econometric estimator/variable dropped: missing={term_diff['missing']}")
        else:
            warnings.append(f"Econometric estimator/variable dropped: missing={term_diff['missing']}")

    o_pos, o_neg = _net_directional_sign(orig_text)
    c_pos, c_neg = _net_directional_sign(rewritten_text)
    if o_pos > 0 and o_neg == 0 and c_neg > 0 and c_pos == 0:
        errors.append("Directional polarity reversal: positive effect flipped to negative.")
    elif o_neg > 0 and o_pos == 0 and c_pos > 0 and c_neg == 0:
        errors.append("Directional polarity reversal: negative effect flipped to positive.")

    orig_has_corr = bool(_CORRELATIONAL_RE.search(orig_text))
    orig_has_causal = bool(_CAUSAL_CLAIM_RE.search(orig_text))
    cand_has_causal = bool(_CAUSAL_CLAIM_RE.search(rewritten_text))
    if orig_has_corr and not orig_has_causal and cand_has_causal:
        errors.append("Causal red-line violation: correlational source escalated to causal claim.")

    cliches = detect_ai_cliches(rewritten_text)
    zero_factual_corruption = len(errors) == 0
    zero_ai_cliches = len(cliches) == 0

    if forbid_ai_cliches and not zero_ai_cliches:
        cliche_desc = ", ".join(f"{h['rule']}('{h['match']}')" for h in cliches)
        errors.append(f"AI cliché patterns detected: {cliche_desc}")

    passed = len(errors) == 0
    return EconAuditResult(
        passed=passed,
        zero_factual_corruption=zero_factual_corruption,
        zero_ai_cliches=zero_ai_cliches,
        errors=errors,
        warnings=warnings,
        cliche_hits=cliches,
        details={
            "numbers": num_diff,
            "negative_signs": neg_diff,
            "significance_stars": star_diff,
            "locators": loc_diff,
            "citations": cite_diff,
            "polarity": pol_diff,
            "inline_math": math_diff,
            "econometric_terms": term_diff,
        },
    )


def run_self_test() -> Dict[str, Any]:
    src = (
        "In Column (3) of Table 4, Panel A, the 2SLS estimate on FinTech_Exposure for non-SOEs is "
        "-0.042*** (t = -3.18, p < 0.01), which is associated with a 4.2 percentage "
        "point reduction in firm ROA following Fama and French (1993) and Acemoglu et al. (2001)."
    )
    good_rewrite = (
        "Table 4 (Panel A, Column 3) reports a 2SLS coefficient of -0.042*** "
        "(t = -3.18, p < 0.01) on FinTech_Exposure among non-SOEs; consistent with Fama and French (1993) "
        "and Acemoglu et al. (2001), this estimate is associated with a 4.2 percentage "
        "point decline in firm ROA."
    )
    cases = [
        ("valid_invariant_rewrite", good_rewrite, True),
        ("dropped_minus_sign", good_rewrite.replace("-0.042***", "0.042***"), False),
        ("altered_significance_stars", good_rewrite.replace("-0.042***", "-0.042**"), False),
        ("altered_column_locator", good_rewrite.replace("Column 3", "Column 2"), False),
        ("altered_citation_year", good_rewrite.replace("1993", "1995"), False),
        ("dropped_non_soe_polarity", good_rewrite.replace("non-SOEs", "SOEs"), False),
        ("correlational_to_causal_escalation", good_rewrite.replace("is associated with", "causes"), False),
        ("flipped_directional_polarity", good_rewrite.replace("decline", "increase"), False),
    ]
    cs_src = (
        "In Table 2, our zero-shot ResNet-50 model trained with lr = 1e-4 achieves 78.4 ± 0.3% Top-1 accuracy [12, 15], "
        "improving upon the supervised baseline by 2.1%."
    )
    cs_good = (
        "Trained at lr = 1e-4 under a zero-shot setting, our ResNet-50 architecture reaches 78.4 ± 0.3% Top-1 accuracy "
        "in Table 2 [12, 15], improving on the supervised baseline by 2.1%."
    )
    biomed_src = (
        "In Figure 3, Cox regression indicates an adjusted HR of 0.64 (95% CI 0.51 to 0.80, p < 0.001) vs. placebo, "
        "with no significant difference in adverse events."
    )
    biomed_good = (
        "Compared against placebo, Figure 3 shows an adjusted Cox HR of 0.64 (95% CI 0.51 to 0.80, p < 0.001), "
        "while adverse events show no significant difference."
    )
    extra_cases = [
        ("cs_valid_scientific_notation_and_ci", cs_src, cs_good, True),
        ("cs_altered_learning_rate_exponent", cs_src, cs_good.replace("1e-4", "1e-3"), False),
        ("cs_dropped_zero_shot_scope", cs_src, cs_good.replace("zero-shot ", ""), False),
        ("cs_altered_ieee_citation", cs_src, cs_good.replace("[12, 15]", "[12, 16]"), False),
        ("biomed_valid_hr_ci_placebo", biomed_src, biomed_good, True),
        ("biomed_dropped_placebo_control", biomed_src, biomed_good.replace("placebo", "control"), False),
        ("biomed_dropped_no_significant", biomed_src, biomed_good.replace("no significant", "minimal"), False),
    ]
    results = []
    for name, cand, expected_pass in cases:
        res = audit_econ_rewrite(src, cand, forbid_ai_cliches=True)
        assert res.passed == expected_pass, f"Self-test '{name}' failed: {res.errors}"
        results.append({"case": name, "passed": res.passed, "errors": res.errors})
    for name, s_txt, cand, expected_pass in extra_cases:
        res = audit_econ_rewrite(s_txt, cand, forbid_ai_cliches=True)
        assert res.passed == expected_pass, f"Self-test '{name}' failed: {res.errors}"
        results.append({"case": name, "passed": res.passed, "errors": res.errors})
    return {"all_passed": True, "n_cases": len(results), "cases": results}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--orig", type=str)
    parser.add_argument("--rewrite", type=str)
    parser.add_argument("--forbid-cliches", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2, ensure_ascii=False))
        return 0
    if args.orig is None or args.rewrite is None:
        parser.error("Provide --orig and --rewrite, or --self-test.")
    res = audit_econ_rewrite(args.orig, args.rewrite, forbid_ai_cliches=args.forbid_cliches)
    print(json.dumps(asdict(res), indent=2, ensure_ascii=False))
    return 0 if res.passed else 1


if __name__ == "__main__":
    sys.exit(main())
