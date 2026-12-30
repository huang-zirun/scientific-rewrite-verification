"""重建 430 对受控扰动集并落盘，用 roberta-large(L17) 与 DEPO 所用 deberta-xlarge-mnli(L40) 两种骨干计算 BERTScore。

扰动构造逻辑逐行复制自 supporting/deberta_verifier/src/eval_perturbation_and_465.py
（worker_perturbation，随机种子 20261117），以保证与已报告的 430 对一致；运行后核对各类数量。
"""
from __future__ import annotations

import json
import re
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
P1 = ROOT / "supporting" / "econ_hip_v1"
P2 = ROOT / "supporting" / "multidomain_v2"
AV = ROOT / "supporting" / "deberta_verifier"
OUT = ROOT / "data" / "results" / "results"
for p in (AV / "src", P2 / "src", P1 / "src" / "eval", P1 / "src" / "modeling",
          ROOT / "src" / "verifiers"):
    sys.path.insert(0, str(p))

from build_verifier_dataset import (  # noqa: E402
    make_direction_flip, make_entity_role_swap, make_numeric_cross_swap, make_qualifier_flip_or_overgeneralize)
from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from metrics_en import NativeBERTScoreEN  # noqa: E402
from segment_decoder import split_empirical_sentences  # noqa: E402
from tier1_symbolic_en import compute_net_change_rate  # noqa: E402

EXPECTED = {"faithful_high_restruct": 120, "numeric_cross_swap_same_multiset": 80, "propositional_inversion": 60,
            "entity_role_swap_same_lexicon": 25, "scope_polarity_drop": 60, "locator_or_star_shift": 50,
            "minus_sign_drop": 35}


def jl(p: Path):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def zfc(a, b):
    return audit_econ_rewrite(a, b, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption


def build_cases():
    rng = random.Random(20261117)
    test_a = jl(P1 / "data" / "frozen_test_en.jsonl")
    test_b = jl(P2 / "data" / "test_quant_multidomain_en.jsonl")
    cases = defaultdict(list)
    for rows, minw, minch, cap in ((test_a, 18, 0.25, 50), (test_b, 16, 0.28, 120)):
        for r in rows:
            hs, as_ = split_empirical_sentences(r["human_text"]), split_empirical_sentences(r["ai_h2l_text"])
            if len(hs) == len(as_):
                for h, a in zip(hs, as_):
                    if (len(h.split()) >= minw and zfc(h, a) and compute_net_change_rate(h, a) >= minch
                            and len(cases["faithful_high_restruct"]) < cap):
                        cases["faithful_high_restruct"].append((h, a))
    for r in test_a + test_b:
        for s in split_empirical_sentences(r["human_text"]):
            if len(s.split()) < 15:
                continue
            if len(cases["numeric_cross_swap_same_multiset"]) < 80:
                sw = make_numeric_cross_swap(s, rng)
                if sw and zfc(s, sw):
                    cases["numeric_cross_swap_same_multiset"].append((s, sw))
            if len(cases["minus_sign_drop"]) < 50 and re.search(r"(?<![A-Za-z0-9])-\d+\.\d+", s):
                cor = re.sub(r"(?<![A-Za-z0-9])-(\d+\.\d+)", r"\1", s, count=1)
                if cor != s:
                    cases["minus_sign_drop"].append((s, cor))
            if len(cases["locator_or_star_shift"]) < 50:
                if "***" in s:
                    cases["locator_or_star_shift"].append((s, s.replace("***", "*", 1)))
                elif re.search(r"\b(Table|Figure|Column|Panel|Equation|Section)\s+(\d+)\b", s):
                    cor = re.sub(r"\b(Table|Figure|Column|Panel|Equation|Section)\s+(\d+)\b",
                                 lambda m: f"{m.group(1)} {int(m.group(2)) + 1}", s, count=1)
                    cases["locator_or_star_shift"].append((s, cor))
            if len(cases["scope_polarity_drop"]) < 60:
                q = make_qualifier_flip_or_overgeneralize(s, rng)
                if q:
                    cases["scope_polarity_drop"].append((s, q))
            if len(cases["propositional_inversion"]) < 60:
                d = make_direction_flip(s, rng)
                if d:
                    cases["propositional_inversion"].append((s, d))
            if len(cases["entity_role_swap_same_lexicon"]) < 25:
                e = make_entity_role_swap(s)
                if e:
                    cases["entity_role_swap_same_lexicon"].append((s, e))
    canonical = json.loads((OUT / "_canonical_swaps.json").read_text(encoding="utf-8"))
    for p in canonical:
        if len(cases["entity_role_swap_same_lexicon"]) < 25:
            cases["entity_role_swap_same_lexicon"].append(tuple(p))
    return cases


def main():
    cases = build_cases()
    counts = {k: len(v) for k, v in cases.items()}
    print("counts", counts, "match_expected", counts == EXPECTED)
    with (OUT / "perturbation_430_pairs.jsonl").open("w", encoding="utf-8") as f:
        for cat, pairs in cases.items():
            for i, (s, c) in enumerate(pairs):
                f.write(json.dumps({"id": f"{cat}_{i:03d}", "category": cat, "source": s, "candidate": c}, ensure_ascii=False) + "\n")
    report = {"counts": counts, "match_expected_counts": counts == EXPECTED, "backbones": {}}
    for name, mid, layer in (("roberta_large_L17", "FacebookAI/roberta-large", 17),
                             ("deberta_xlarge_mnli_L40", "microsoft/deberta-xlarge-mnli", 40)):
        bs = NativeBERTScoreEN(model_id=mid, num_layers=layer)
        report["backbones"][name] = {}
        for cat, pairs in cases.items():
            _, _, f1 = bs.score([c for _, c in pairs], [s for s, _ in pairs], batch_size=16)
            f1 = np.asarray(f1)
            report["backbones"][name][cat] = {
                "n": len(pairs), "mean_f1": round(float(f1.mean()), 4), "min_f1": round(float(f1.min()), 4),
                "pass_rate_at_0.85": round(float((f1 >= 0.85).mean()), 4),
                "pass_rate_at_0.90": round(float((f1 >= 0.90).mean()), 4)}
        del bs
    (OUT / "perturbation_bertscore_backbones.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["backbones"], indent=1))


if __name__ == "__main__":
    main()
