#!/usr/bin/env python3
"""Reproduce matched-skip-rate random-skip negative controls (2 seeds) on CPU using the
exact frozen candidate pool + Academic DeBERTa cache from 261117/261119.

Matches G4_dual_seg_p50_greedy skip rates (econ ~39.2%, md ~47.3%) so we can evaluate
G4, G11, and random-skip controls side-by-side on all 8 detectors (static, adaptive A,
independent B, Desklib, Binoculars, etc.).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
W = ROOT / "work"
P1 = W / "261117-英文经管HIP微调与双层解码"
P2 = W / "261117-跨学科定量实证语料扩充与微调"
P3 = W / "261117-学术版DeBERTa核查模型微调与实测"
GT = W / "261119-原生模型前置句级筛选探针"
OUT_DIR = W / "261124-ACL2027保真改写论文补实验" / "detectors" / "results" / "gating_controls"

for p in (
    ROOT / "src" / "verifiers",
    P1 / "src" / "modeling",
    P1 / "src" / "eval",
    P2 / "src",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from tier1_symbolic_en import check_tier1_segment, compute_net_change_rate  # noqa: E402


def sha_key(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seg_t2_cache = json.loads((GT / "main" / "seg_t2_acad_cache.json").read_text(encoding="utf-8"))
    tf = tb = th = 0.50

    for bench, raw_tag, ref_gen_p in (
        ("econ", "econ_v2_multidomain_twotier", P3 / "results" / "generations" / "econ_v2_acad_verifier_targeted_retry.jsonl"),
        ("md", "md_v2_multidomain_twotier", P3 / "results" / "generations" / "md_v2_acad_verifier_targeted_retry.jsonl"),
    ):
        g4_rows = load_jsonl(GT / "main" / "sim_decoupled" / f"{bench}_G4_dual_seg_p50_greedy.jsonl")
        tot_s = sum(r["meta"]["n_segments"] for r in g4_rows)
        tot_sk = sum(r["meta"]["n_pre_skipped"] for r in g4_rows)
        target_skip_rate = tot_sk / max(tot_s, 1)

        ref_rows = load_jsonl(ref_gen_p)
        raw = json.loads((P2 / "results" / "raw_segment_cands" / f"{raw_tag}_seg_cands.json").read_text(encoding="utf-8"))
        extra = json.loads((P3 / "results" / "retry_cands" / f"{bench}_extra_retry_cands.json").read_text(encoding="utf-8"))
        extra_map = extra["extra_cands"]
        flat_segs = raw["flat_segs"]
        spans = raw["spans"]
        merged_grid = [list(c_row) + extra_map.get(str(i), []) for i, c_row in enumerate(raw["cand_grid"])]

        # Precompute greedy winner per segment
        greedy_win: List[str] = []
        for g_idx, s_orig in enumerate(flat_segs):
            opts = []
            for c in merged_grid[g_idx]:
                chk = check_tier1_segment(
                    s_orig, c, min_len_ratio=0.70, max_len_ratio=1.32, strict_acronyms=False, forbid_ai_cliches=True
                )
                if not chk["passed"] or chk["net_change_rate"] < 0.08:
                    continue
                t2 = seg_t2_cache.get(sha_key(s_orig + "\n<SEP>\n" + c))
                if not t2:
                    continue
                fp, bp, harm = t2
                if fp >= tf and bp >= tb and harm >= th:
                    opts.append((float(chk["net_change_rate"]) + 0.15 * float(harm), c))
            greedy_win.append(max(opts, key=lambda x: x[0])[1] if opts else s_orig)

        for seed_tag, seed in (("s1", 20261119), ("s2", 20261120)):
            rng = random.Random(seed)
            out_rows = []
            sk_tot = seg_tot = 0
            for r_ref, (st_i, ed_i) in zip(ref_rows, spans):
                orig_p = r_ref["input_text"]
                final_segs = []
                n_sk = 0
                for g_idx in range(st_i, ed_i):
                    seg_tot += 1
                    if rng.random() < target_skip_rate:
                        final_segs.append(flat_segs[g_idx])
                        n_sk += 1
                        sk_tot += 1
                    else:
                        final_segs.append(greedy_win[g_idx])
                joined = " ".join(final_segs).strip()
                if not audit_econ_rewrite(orig_p, joined, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
                    repaired = list(final_segs)
                    for loc_k in range(ed_i - st_i):
                        repaired[loc_k] = flat_segs[st_i + loc_k]
                        if audit_econ_rewrite(orig_p, " ".join(repaired), forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
                            joined = " ".join(repaired).strip()
                            break
                    else:
                        joined = orig_p
                out_rows.append(
                    {
                        "eval_id": r_ref["eval_id"],
                        "subset": r_ref.get("subset", "?"),
                        "discipline": r_ref.get("discipline", "econ_fin" if bench == "econ" else "?"),
                        "input_text": orig_p,
                        "output_text": joined,
                        "meta": {
                            "n_segments": ed_i - st_i,
                            "n_pre_skipped": n_sk,
                            "target_skip_rate": round(target_skip_rate, 4),
                            "net_change_rate": compute_net_change_rate(orig_p, joined),
                        },
                    }
                )
            out_p = OUT_DIR / f"{bench}_R_rand_match_{seed_tag}.jsonl"
            with out_p.open("w", encoding="utf-8") as f:
                for row in out_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                f"[gating_ctrl] {out_p.name}: target={target_skip_rate*100:.2f}% actual={sk_tot/max(seg_tot,1)*100:.2f}% n={len(out_rows)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
