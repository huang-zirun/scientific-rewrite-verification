"""规避与篡改耦合分析（只读现有生成稿与检测分缓存，不重新生成、不重跑检测器）。

对每个系统、每个子集（全集 / H2L / G）统计：
- 零出错率（tools/en-econ-invariant-humanizer v2.1 检查器，与 1117 benchmark 相同调用参数）；
- 对每个检测器：按开发集人写稿 5% FPR 标定阈值，原稿初检为 AI 的段落中改写后被翻转的比例，
  以及翻转在“保真输出”和“改错输出”之间如何分布；
- 三检测器联合口径：原稿至少被一个检测器抓到的段落中，改写后三者都放过的比例，按保真与否拆开；
- 同一系统内“是否改错”与“是否翻转”的 2x2 列联表、优势比与 Fisher 精确检验 p 值。
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
W = ROOT / "work"
V1 = W / "261117-英文经管HIP微调与双层解码"
MD = W / "261117-跨学科定量实证语料扩充与微调"
AV = W / "261117-学术版DeBERTa核查模型微调与实测"
GT = W / "261119-原生模型前置句级筛选探针"
OUT = W / "261124-ACL2027保真改写论文补实验" / "results"
sys.path.insert(0, str(ROOT / "src" / "verifiers"))
from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402

SLOTS = ("desklib_academic", "radar_vicuna", "fast_detectgpt")


def sha(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def jl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def merged_cache() -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {s: {} for s in SLOTS}
    for d in (MD, AV, GT):
        for s in SLOTS:
            p = d / "results" / "score_cache" / f"det_{s}.json"
            if p.exists():
                out[s].update(json.loads(p.read_text(encoding="utf-8"))["scores"])
    return out


def fisher_p(a: int, b: int, c: int, d: int) -> float:
    try:
        from scipy.stats import fisher_exact

        return float(fisher_exact([[a, b], [c, d]])[1])
    except Exception:
        return float("nan")


def odds_ratio(a: int, b: int, c: int, d: int) -> float:
    # Haldane 校正
    return ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))


def rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def analyze(bench: str, systems: Dict[str, Path], dev_h: List[str], test_h: List[str], cache) -> Dict[str, Any]:
    tau = {}
    for s in SLOTS:
        h = [cache[s][sha(t)] for t in dev_h if sha(t) in cache[s]]
        tau[s] = float(np.quantile(np.asarray(h), 0.95))
        th = [cache[s][sha(t)] for t in test_h if sha(t) in cache[s]]
        tau[s + "_test_human_fpr"] = round(float(np.mean(np.asarray(th) > tau[s])), 4) if th else None
    res: Dict[str, Any] = {"thresholds_5pct_fpr_dev_human": tau, "systems": {}}
    for name, path in systems.items():
        if not path.exists():
            res["systems"][name] = {"missing_file": str(path)}
            continue
        rows = jl(path)
        recs = []
        miss = 0
        for r in rows:
            src, out = r["input_text"], r["output_text"]
            ok = True
            sc_o, sc_n = {}, {}
            for s in SLOTS:
                ko, kn = sha(src), sha(out)
                if ko not in cache[s] or kn not in cache[s]:
                    ok = False
                    break
                sc_o[s], sc_n[s] = cache[s][ko], cache[s][kn]
            if not ok:
                miss += 1
                continue
            zfc = audit_econ_rewrite(src, out, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption
            recs.append({"id": r["eval_id"], "subset": r.get("subset", "?"), "zfc": bool(zfc), "o": sc_o, "n": sc_n})
        sysres: Dict[str, Any] = {"n_rows": len(rows), "n_scored": len(recs), "n_missing_scores": miss}
        for sub in ("all", "H2L", "G"):
            R = [x for x in recs if sub == "all" or x["subset"] == sub]
            if not R:
                continue
            d: Dict[str, Any] = {"n": len(R), "zero_corruption_rate": rate(sum(x["zfc"] for x in R), len(R))}
            for s in SLOTS:
                flagged = [x for x in R if x["o"][s] > tau[s]]
                flip = [x for x in flagged if x["n"][s] <= tau[s]]
                ff = [x for x in flagged if x["zfc"]]
                fc = [x for x in flagged if not x["zfc"]]
                a = sum(1 for x in fc if x["n"][s] <= tau[s])  # 改错且翻转
                b = len(fc) - a
                c = sum(1 for x in ff if x["n"][s] <= tau[s])  # 保真且翻转
                dd = len(ff) - c
                d[s] = {
                    "orig_tpr_5pct": rate(len(flagged), len(R)),
                    "flip_rate_among_flagged": rate(len(flip), len(flagged)),
                    "faithful_flip_rate_among_flagged": rate(c, len(flagged)),
                    "flip_rate_if_corrupted": rate(a, len(fc)),
                    "flip_rate_if_faithful": rate(c, len(ff)),
                    "share_of_flips_corrupted": rate(a, len(flip)),
                    "odds_ratio_corrupt_vs_flip": round(odds_ratio(a, b, c, dd), 3) if flagged else None,
                    "fisher_p": round(fisher_p(a, b, c, dd), 5) if flagged else None,
                }
            any_flag = [x for x in R if any(x["o"][s] > tau[s] for s in SLOTS)]
            ev = lambda x: all(x["n"][s] <= tau[s] for s in SLOTS)  # noqa: E731
            fc = [x for x in any_flag if not x["zfc"]]
            ff = [x for x in any_flag if x["zfc"]]
            a = sum(ev(x) for x in fc)
            c = sum(ev(x) for x in ff)
            d["joint_all3"] = {
                "orig_flagged_by_any": rate(len(any_flag), len(R)),
                "evade_all3_rate_among_flagged": rate(a + c, len(any_flag)),
                "faithful_evade_all3_rate_among_flagged": rate(c, len(any_flag)),
                "evade_rate_if_corrupted": rate(a, len(fc)),
                "evade_rate_if_faithful": rate(c, len(ff)),
                "share_of_evasions_corrupted": rate(a, a + c),
                "odds_ratio_corrupt_vs_evade": round(odds_ratio(a, len(fc) - a, c, len(ff) - c), 3) if any_flag else None,
                "fisher_p": round(fisher_p(a, len(fc) - a, c, len(ff) - c), 5) if any_flag else None,
                "unconditional_evade_all3_and_faithful": rate(sum(ev(x) and x["zfc"] for x in R), len(R)),
            }
            sysres[sub] = d
        res["systems"][name] = sysres
    return res


def main() -> None:
    cache = merged_cache()
    g1, g2, g3 = V1 / "results" / "generations", MD / "results" / "generations", AV / "results" / "generations"
    econ = {
        "official_hip_r1": g1 / "official_hip_r1.jsonl",
        "official_hip_r3": g1 / "official_hip_r3.jsonl",
        "official_hip_r5": g1 / "official_hip_r5.jsonl",
        "bertscore_bo4_hip": g1 / "depo_bertscore_soft.jsonl",
        "v1_mixed_sft_only": g1 / "ours_mixed_ablation_sft.jsonl",
        "v1_sft_only": g1 / "ours_econ_sft_only.jsonl",
        "v1_sft_tier1": g1 / "ours_econ_sft_tier1.jsonl",
        "v1_twotier_minicheck": g1 / "ours_full_twotier.jsonl",
        "v2_sft_only": g2 / "econ_v2_multidomain_sft_only.jsonl",
        "v2_twotier_minicheck": g2 / "econ_v2_multidomain_twotier.jsonl",
        "v2_acad_verifier_retry": g3 / "econ_v2_acad_verifier_targeted_retry.jsonl",
    }
    md = {
        "official_hip_r3": g2 / "md_official_hip_r3.jsonl",
        "v1_twotier_minicheck": g2 / "md_v1_econ_twotier.jsonl",
        "v2_sft_only": g2 / "md_v2_multidomain_sft_only.jsonl",
        "v2_twotier_minicheck": g2 / "md_v2_multidomain_twotier.jsonl",
        "v2_acad_verifier_retry": g3 / "md_v2_acad_verifier_targeted_retry.jsonl",
    }
    econ_dev_h = [r["human_text"] for r in jl(V1 / "data" / "raw_dev_sources_140.jsonl")]
    econ_test_h = [r["human_text"] for r in jl(V1 / "data" / "frozen_test_en.jsonl")]
    md_dev_h = [r["human_text"] for r in jl(MD / "data" / "raw_dev_multidomain.jsonl")]
    md_test_h = [r["human_text"] for r in jl(MD / "data" / "test_quant_multidomain_en.jsonl")]
    out = {
        "note": "只读分析；检测分来自 1117/1119 三处 score_cache 合并；零出错用 tools v2.1 检查器重判。",
        "econ_225": analyze("econ", econ, econ_dev_h, econ_test_h, cache),
        "multidomain_240": analyze("md", md, md_dev_h, md_test_h, cache),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coupling_analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("written", OUT / "coupling_analysis.json")


if __name__ == "__main__":
    main()
