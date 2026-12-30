#!/usr/bin/env python3
"""Edit-Rate-Matched High-Restructuring Perturbation Audit (Zero Retraining).

Addresses Reviewer B's critique of Table 2:
In the original 430-pair benchmark, the 120 accurate pairs are high-restructuring
rewrites (R >= 0.25, mean R = 0.469), whereas 310 localized corruptions were injected
directly onto unmodified source sentences (mean R = 0.00-0.18) to demonstrate BERTScore's
fidelity illusion.

This script builds an edit-rate-matched negative suite by injecting the exact same six
corruption categories onto the ALREADY RESTRUCTURED accurate candidates `a` from the 120
held-out test pairs, yielding pairs `(h, corrupt(a))` with R >= 0.25 (matching positives).
It then evaluates:
  1. Trivial edit-rate threshold shortcut (R >= 0.25) -> collapses to ~50% balanced acc.
  2. Stage 1 deterministic rules (`audit_econ_rewrite`)
  3. Vanilla `lytang/MiniCheck-DeBERTa-v3-Large` (bidirectional)
  4. Adapted `academic_deberta_verifier_best` (bidirectional, tau = 0.50)
  5. Stage 1 + Adapted DeBERTa

Usage:
  # Build and verify edit-rate-matched test pairs only (works anywhere, no weights needed):
  python3 eval_high_edit_negatives.py --build-only

  # Run full verifier evaluation on workstation with weights (~2 min on Apple M5 Pro):
  python3 eval_high_edit_negatives.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
W = ROOT / "work"
V1 = W / "261117-英文经管HIP微调与双层解码"
AV = W / "261117-学术版DeBERTa核查模型微调与实测"
EXP24 = W / "261124-ACL2027保真改写论文补实验"

for p in (
    ROOT / "src" / "verifiers",
    V1 / "src" / "modeling",
    AV / "src",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import types

# Avoid pulling in MLX via segment_decoder when only importing pure-Python perturbation operators
if "segment_decoder" not in sys.modules:
    _stub = types.ModuleType("segment_decoder")
    _stub.group_into_empirical_segments = None  # type: ignore[attr-defined]
    _stub.split_empirical_sentences = None  # type: ignore[attr-defined]
    sys.modules["segment_decoder"] = _stub

from build_verifier_dataset import (  # noqa: E402
    make_direction_flip,
    make_entity_role_swap,
    make_numeric_cross_swap,
    make_qualifier_flip_or_overgeneralize,
)
from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from tier1_symbolic_en import compute_net_change_rate  # noqa: E402

PERT_430_PATH = EXP24 / "main" / "perturbation_430_pairs.jsonl"
OUT_PAIRS_PATH = EXP24 / "main" / "perturbation_high_edit_matched_pairs.jsonl"
OUT_SUMMARY_PATH = EXP24 / "main" / "high_edit_rate_negatives_audit.json"
CKPT_DIR = AV / "checkpoints" / "academic_deberta_verifier_best"


def build_matched_pairs(seed: int = 20261220) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows = [json.loads(l) for l in PERT_430_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    positives = [r for r in rows if r["category"] == "faithful_high_restruct"]
    assert len(positives) == 120, f"Expected 120 positives, got {len(positives)}"

    out: List[Dict[str, Any]] = []
    # Include all 120 positives
    for r in positives:
        ncr = compute_net_change_rate(r["source"], r["candidate"])
        out.append({
            "id": r["id"],
            "category": "faithful_high_restruct",
            "label": 1,
            "source": r["source"],
            "candidate": r["candidate"],
            "edit_rate": round(ncr, 4),
        })

    # Inject six corruption categories directly onto the restructured candidates `a`
    neg_counts: Dict[str, int] = defaultdict(int)
    for r in positives:
        h = r["source"]
        a = r["candidate"]

        # 1. Swapped number bindings (must preserve numeric multiset vs `a`)
        sw = make_numeric_cross_swap(a, rng)
        if sw and sw != a and audit_econ_rewrite(a, sw, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
            ncr = compute_net_change_rate(h, sw)
            if ncr >= 0.25:
                idx = neg_counts["numeric_cross_swap_high_R"]
                neg_counts["numeric_cross_swap_high_R"] += 1
                out.append({
                    "id": f"highR_numswap_{idx:03d}",
                    "category": "numeric_cross_swap_high_R",
                    "label": 0,
                    "source": h,
                    "candidate": sw,
                    "edit_rate": round(ncr, 4),
                })

        # 2. Omitted minus sign
        if re.search(r"(?<![A-Za-z0-9])-\d+(?:\.\d+)?", a):
            cor = re.sub(r"(?<![A-Za-z0-9])-(\d+(?:\.\d+)?)", r"\1", a, count=1)
            if cor != a:
                ncr = compute_net_change_rate(h, cor)
                if ncr >= 0.25:
                    idx = neg_counts["minus_sign_drop_high_R"]
                    neg_counts["minus_sign_drop_high_R"] += 1
                    out.append({
                        "id": f"highR_signdrop_{idx:03d}",
                        "category": "minus_sign_drop_high_R",
                        "label": 0,
                        "source": h,
                        "candidate": cor,
                        "edit_rate": round(ncr, 4),
                    })

        # 3. Altered locator or significance star
        loc_cor = None
        if "***" in a:
            loc_cor = a.replace("***", "*", 1)
        elif re.search(r"\b(Table|Figure|Column|Panel|Equation|Section)\s+(\d+)\b", a):
            loc_cor = re.sub(
                r"\b(Table|Figure|Column|Panel|Equation|Section)\s+(\d+)\b",
                lambda m: f"{m.group(1)} {int(m.group(2)) + 1}",
                a,
                count=1,
            )
        if loc_cor and loc_cor != a:
            ncr = compute_net_change_rate(h, loc_cor)
            if ncr >= 0.25:
                idx = neg_counts["locator_or_star_shift_high_R"]
                neg_counts["locator_or_star_shift_high_R"] += 1
                out.append({
                    "id": f"highR_locshift_{idx:03d}",
                    "category": "locator_or_star_shift_high_R",
                    "label": 0,
                    "source": h,
                    "candidate": loc_cor,
                    "edit_rate": round(ncr, 4),
                })

        # 4. Omitted/altered scope or polarity qualifier
        q_cor = make_qualifier_flip_or_overgeneralize(a, rng)
        if q_cor and q_cor != a:
            ncr = compute_net_change_rate(h, q_cor)
            if ncr >= 0.25:
                idx = neg_counts["scope_polarity_drop_high_R"]
                neg_counts["scope_polarity_drop_high_R"] += 1
                out.append({
                    "id": f"highR_scope_{idx:03d}",
                    "category": "scope_polarity_drop_high_R",
                    "label": 0,
                    "source": h,
                    "candidate": q_cor,
                    "edit_rate": round(ncr, 4),
                })

        # 5. Inverted propositional direction
        d_cor = make_direction_flip(a, rng)
        if d_cor and d_cor != a:
            ncr = compute_net_change_rate(h, d_cor)
            if ncr >= 0.25:
                idx = neg_counts["propositional_inversion_high_R"]
                neg_counts["propositional_inversion_high_R"] += 1
                out.append({
                    "id": f"highR_dirinv_{idx:03d}",
                    "category": "propositional_inversion_high_R",
                    "label": 0,
                    "source": h,
                    "candidate": d_cor,
                    "edit_rate": round(ncr, 4),
                })

        # 6. Swapped entity/variable roles
        e_cor = make_entity_role_swap(a)
        if e_cor and e_cor != a:
            ncr = compute_net_change_rate(h, e_cor)
            if ncr >= 0.25:
                idx = neg_counts["entity_role_swap_high_R"]
                neg_counts["entity_role_swap_high_R"] += 1
                out.append({
                    "id": f"highR_roleswap_{idx:03d}",
                    "category": "entity_role_swap_high_R",
                    "label": 0,
                    "source": h,
                    "candidate": e_cor,
                    "edit_rate": round(ncr, 4),
                })

    with OUT_PAIRS_PATH.open("w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


def evaluate_pairs(pairs: List[Dict[str, Any]], build_only: bool = False) -> Dict[str, Any]:
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in pairs:
        by_cat[r["category"]].append(r)

    summary: Dict[str, Any] = {
        "n_total": len(pairs),
        "n_pos": sum(1 for r in pairs if r["label"] == 1),
        "n_neg": sum(1 for r in pairs if r["label"] == 0),
        "categories": {},
    }

    # Always compute Edit-Rate-Only shortcut + Stage 1 rule pass rates (no GPU/weights needed)
    for cat, items in by_cat.items():
        r_vals = [x["edit_rate"] for x in items]
        t1_pass = [
            audit_econ_rewrite(x["source"], x["candidate"], forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption
            for x in items
        ]
        summary["categories"][cat] = {
            "n": len(items),
            "label": items[0]["label"],
            "mean_R": round(sum(r_vals) / len(r_vals), 4),
            "min_R": round(min(r_vals), 4),
            "frac_R_ge_025": round(sum(v >= 0.25 for v in r_vals) / len(r_vals), 4),
            "tier1_pass_rate": round(sum(t1_pass) / len(t1_pass), 4),
        }

    if build_only:
        return summary

    if not ((CKPT_DIR / "model.safetensors").exists() or (CKPT_DIR / "pytorch_model.bin").exists()):
        raise FileNotFoundError(
            f"Missing verifier weights in {CKPT_DIR}. Run this script on the workstation containing model.safetensors."
        )

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    from tier2_minicheck import MiniCheckBidirectionalVerifier  # noqa: E402

    cal = json.loads((CKPT_DIR / "calibration_config.json").read_text(encoding="utf-8"))
    tf, tb, th = float(cal["min_forward_prob"]), float(cal["min_backward_prob"]), float(cal["min_harmonic_score"])

    srcs = [r["source"] for r in pairs]
    cnds = [r["candidate"] for r in pairs]

    acad = MiniCheckBidirectionalVerifier(str(CKPT_DIR))
    a_fwd = acad.score_pairs(srcs, cnds, batch_size=16)
    a_bwd = acad.score_pairs(cnds, srcs, batch_size=16)

    van = MiniCheckBidirectionalVerifier("lytang/MiniCheck-DeBERTa-v3-Large")
    v_fwd = van.score_pairs(srcs, cnds, batch_size=16)
    v_bwd = van.score_pairs(cnds, srcs, batch_size=16)

    # Aggregate per category and overall balanced accuracy
    pos_ok = {"r_shortcut": 0, "tier1": 0, "minicheck": 0, "our_deb": 0, "rule_plus_deb": 0}
    neg_rej = {"r_shortcut": 0, "tier1": 0, "minicheck": 0, "our_deb": 0, "rule_plus_deb": 0}
    cat_flags: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))

    for r, af, ab, vf, vb in zip(pairs, a_fwd, a_bwd, v_fwd, v_bwd):
        t1 = int(audit_econ_rewrite(r["source"], r["candidate"], forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption)
        rs = int(r["edit_rate"] >= 0.25)
        ah = 2.0 * af * ab / max(af + ab, 1e-8)
        vh = 2.0 * vf * vb / max(vf + vb, 1e-8)
        a_ok = int(af >= tf and ab >= tb and ah >= th)
        v_ok = int(vf >= 0.65 and vb >= 0.45 and vh >= 0.55)
        jt = int(bool(t1) and bool(a_ok))

        for k, flag in (("r_shortcut", rs), ("tier1", t1), ("minicheck", v_ok), ("our_deb", a_ok), ("rule_plus_deb", jt)):
            cat_flags[r["category"]][k].append(flag)
            if r["label"] == 1:
                pos_ok[k] += flag
            else:
                neg_rej[k] += (1 - flag)

    for cat, fl in cat_flags.items():
        for k, arr in fl.items():
            summary["categories"][cat][f"{k}_pass_rate"] = round(sum(arr) / len(arr), 4)

    n_pos = summary["n_pos"]
    n_neg = summary["n_neg"]
    summary["overall_balanced_accuracy"] = {}
    for k in pos_ok:
        tpr = pos_ok[k] / max(n_pos, 1)
        tnr = neg_rej[k] / max(n_neg, 1)
        summary["overall_balanced_accuracy"][k] = {
            "pos_pass_rate": round(tpr, 4),
            "neg_reject_rate": round(tnr, 4),
            "balanced_accuracy": round(0.5 * (tpr + tnr), 4),
        }

    # Also verify reproduction consistency on the original 430-pair benchmark (Table 2)
    orig_430 = [json.loads(l) for l in PERT_430_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    o_srcs = [r["source"] for r in orig_430]
    o_cnds = [r["candidate"] for r in orig_430]
    o_af = acad.score_pairs(o_srcs, o_cnds, batch_size=16)
    o_ab = acad.score_pairs(o_cnds, o_srcs, batch_size=16)
    o_pos_ok = o_neg_rej = o_pos_n = o_neg_n = 0
    o_pos_jt = o_neg_jt = 0
    o_by_cat: Dict[str, List[int]] = defaultdict(list)
    for r, af, ab in zip(orig_430, o_af, o_ab):
        t1 = int(audit_econ_rewrite(r["source"], r["candidate"], forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption)
        ah = 2.0 * af * ab / max(af + ab, 1e-8)
        a_ok = int(af >= tf and ab >= tb and ah >= th)
        jt = int(bool(t1) and bool(a_ok))
        o_by_cat[r["category"]].append(jt)
        if r["category"] == "faithful_high_restruct":
            o_pos_n += 1
            o_pos_ok += a_ok
            o_pos_jt += jt
        else:
            o_neg_n += 1
            o_neg_rej += (1 - a_ok)
            o_neg_jt += (1 - jt)
    summary["orig_430_reproduction_check"] = {
        "thresholds": {"tf": tf, "tb": tb, "th": th},
        "our_deb_pos_pass": round(o_pos_ok / max(o_pos_n, 1), 4),
        "our_deb_neg_rej": round(o_neg_rej / max(o_neg_n, 1), 4),
        "our_deb_bal_acc": round(0.5 * (o_pos_ok / max(o_pos_n, 1) + o_neg_rej / max(o_neg_n, 1)), 4),
        "rule_plus_deb_pos_pass": round(o_pos_jt / max(o_pos_n, 1), 4),
        "rule_plus_deb_neg_rej": round(o_neg_jt / max(o_neg_n, 1), 4),
        "rule_plus_deb_bal_acc": round(0.5 * (o_pos_jt / max(o_pos_n, 1) + o_neg_jt / max(o_neg_n, 1)), 4),
        "rule_plus_deb_by_category_pass_rate": {
            c: {"n": len(v), "pass_rate": round(sum(v) / len(v), 4)} for c, v in sorted(o_by_cat.items())
        },
    }

    OUT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true", help="Build pairs and check edit rates + Stage 1 without loading DeBERTa weights")
    args = ap.parse_args()
    pairs = build_matched_pairs()
    res = evaluate_pairs(pairs, build_only=args.build_only)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
