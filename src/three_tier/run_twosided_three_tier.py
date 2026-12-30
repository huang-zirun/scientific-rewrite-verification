#!/usr/bin/env python3
"""Run the EXACT `ours_three_tier` pipeline (Tier 1 + Tier 2 Academic DeBERTa + Tier 3a/3b
audit-only DeepSeek-V4.1-Flash thinking) on the 390 two-sided test human paragraphs
(150 econ + 240 multidomain) for Shill & Nandi (2026) two-sided FPR evaluation.

Reuses the exact prompts & API callers (`call_deepseek_tier3a`, `call_deepseek_tier3b`,
`has_new_raw_latex`) from `phase1_tier3a_select.py` and `phase3_finalize_three_tier.py`,
and keeps MLX and PyTorch MPS in strictly separate subprocesses.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
CFG_PATH = ROOT / "config.json"
W = ROOT / "work"
P1 = W / "261117-英文经管HIP微调与双层解码"
P2 = W / "261117-跨学科定量实证语料扩充与微调"
P3 = W / "261117-学术版DeBERTa核查模型微调与实测"
EXP24 = W / "261124-ACL2027保真改写论文补实验"
DET_DIR = EXP24 / "detectors"
TT_DIR = EXP24 / "three_tier"
CACHE_DIR = TT_DIR / "cache"
GEN_DIR = TT_DIR / "generations"
TMP_DIR = DET_DIR / "results" / "_twosided_tmp"

for p in (
    TT_DIR / "src",
    DET_DIR / "src",
    ROOT / "src" / "verifiers",
    P1 / "src" / "modeling",
    P1 / "src" / "eval",
    P2 / "src",
    P3 / "src",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from gen_twosided_human import load_human_items, save_jsonl  # noqa: E402
from phase1_tier3a_select import call_deepseek_tier3a, has_new_raw_latex  # noqa: E402
from phase3_finalize_three_tier import call_deepseek_tier3b  # noqa: E402
from tier1_symbolic_en import check_tier1_segment, compute_net_change_rate  # noqa: E402

RETRY_TEMPS = [0.25, 0.40, 0.55]


def load_deepseek_cfg() -> Dict[str, Any]:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    return cfg["llm"]["providers"]["deepseek"]


def filter_cands_t12(
    flat_segs: List[str],
    cand_grid: List[List[str]],
    seen_per_seg: List[set[str]] | None = None,
) -> List[List[Dict[str, Any]]]:
    import torch
    from eval_perturbation_and_465 import CKPT_DIR, load_calibrated_thresholds
    from tier2_minicheck import MiniCheckBidirectionalVerifier

    cal = load_calibrated_thresholds()
    tf, tb, th = cal["min_forward_prob"], cal["min_backward_prob"], cal["min_harmonic_score"]
    acad_mc = MiniCheckBidirectionalVerifier(str(CKPT_DIR))

    t1_surv: List[List[Tuple[str, float]]] = []
    flat_src: List[str] = []
    flat_cnd: List[str] = []
    flat_map: List[Tuple[int, int]] = []

    for i, orig in enumerate(flat_segs):
        seen = set(seen_per_seg[i]) if seen_per_seg else set()
        seen.add(orig.strip())
        surv: List[Tuple[str, float]] = []
        for c in cand_grid[i]:
            c_clean = (c or "").strip()
            if not c_clean or c_clean in seen:
                continue
            seen.add(c_clean)
            if has_new_raw_latex(orig, c_clean):
                continue
            chk = check_tier1_segment(
                orig,
                c_clean,
                min_len_ratio=0.70,
                max_len_ratio=1.32,
                strict_acronyms=False,
                forbid_ai_cliches=True,
            )
            if chk["passed"] and chk["net_change_rate"] >= 0.08:
                surv.append((c_clean, float(chk["net_change_rate"])))
        t1_surv.append(surv)
        for j, (c_txt, _) in enumerate(surv):
            flat_src.append(orig)
            flat_cnd.append(c_txt)
            flat_map.append((i, j))

    t2_scores: Dict[Tuple[int, int], Dict[str, Any]] = {}
    if flat_cnd:
        order = sorted(range(len(flat_cnd)), key=lambda idx: len(flat_src[idx]) + len(flat_cnd[idx]))
        bsz = 16
        for st in range(0, len(order), bsz):
            sub_idx = order[st : st + bsz]
            fp_c = acad_mc.score_pairs([flat_src[k] for k in sub_idx], [flat_cnd[k] for k in sub_idx], batch_size=bsz)
            bp_c = acad_mc.score_pairs([flat_cnd[k] for k in sub_idx], [flat_src[k] for k in sub_idx], batch_size=bsz)
            for k, fp, bp in zip(sub_idx, fp_c, bp_c):
                harm = 2.0 * fp * bp / max(fp + bp, 1e-8)
                t2_scores[flat_map[k]] = {
                    "passed": (fp >= tf) and (bp >= tb) and (harm >= th),
                    "fwd": round(float(fp), 4),
                    "bwd": round(float(bp), 4),
                    "harm": round(float(harm), 4),
                }
            if torch.backends.mps.is_available() and (st // bsz) % 6 == 0:
                torch.mps.empty_cache()

    out: List[List[Dict[str, Any]]] = []
    for i in range(len(flat_segs)):
        legal = []
        for j, (c_txt, ncr) in enumerate(t1_surv[i]):
            t2 = t2_scores[(i, j)]
            if t2["passed"]:
                legal.append({"text": c_txt, "ncr": round(ncr, 4), "fwd": t2["fwd"], "bwd": t2["bwd"], "harm": t2["harm"]})
        out.append(legal)
    return out


def phase_filter_init() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_p = CACHE_DIR / "twosided_t12_survivors.json"
    if out_p.exists():
        print(f"[twosided filter_init] cached -> {out_p}", flush=True)
        return
    t0 = time.time()
    raw = json.loads((TMP_DIR / "raw_seg_cands.json").read_text(encoding="utf-8"))
    legal_grid = filter_cands_t12(raw["flat_segs"], raw["cand_grid"])
    payload = {
        "spans": raw["spans"],
        "flat_segs": raw["flat_segs"],
        "legal_grid": legal_grid,
        "mlx_wall_sec": raw.get("mlx_wall_sec", 0.0),
        "filter_wall_sec": round(time.time() - t0, 2),
    }
    out_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    n_ok = sum(1 for x in legal_grid if x)
    print(f"[twosided filter_init] {n_ok}/{len(legal_grid)} segs have T12 survivors ({payload['filter_wall_sec']}s)", flush=True)


def run_tier3a_batch(
    tasks: List[Tuple[int, str, List[Dict[str, Any]]]],
    audit_jsonl: Path,
    ds_cfg: Dict[str, Any],
    workers: int = 24,
) -> Dict[int, Dict[str, Any]]:
    cached: Dict[int, Dict[str, Any]] = {}
    if audit_jsonl.exists():
        for ln in audit_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("api_ok"):
                    cached[int(r["seg_idx"])] = r
    todo = [t for t in tasks if t[0] not in cached and len(t[2]) > 0]
    print(f"[tier3a] total={len(tasks)} cached={len(cached)} todo={len(todo)} workers={workers}", flush=True)
    lock = threading.Lock()
    t0 = time.time()
    done = 0

    def _work(item: Tuple[int, str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        s_idx, src, cands = item
        res = call_deepseek_tier3a(src, [c["text"] for c in cands], ds_cfg)
        return {"seg_idx": s_idx, **res}

    if todo:
        with audit_jsonl.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                for rec in ex.map(_work, todo):
                    with lock:
                        done += 1
                        if rec.get("api_ok"):
                            cached[int(rec["seg_idx"])] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        if done % 200 == 0 or done == len(todo):
                            print(f"  [tier3a] {done}/{len(todo)} elapsed={time.time()-t0:.1f}s", flush=True)
    return cached


def pick_ranked_winners(cands: List[Dict[str, Any]], audit_rec: Dict[str, Any] | None) -> List[Dict[str, Any]]:
    if not audit_rec or not audit_rec.get("api_ok"):
        return []
    verdicts = audit_rec.get("verdicts", {})
    passing = []
    for j, c in enumerate(cands):
        cid = f"C{j+1}"
        v = verdicts.get(cid, {})
        if v.get("faithful") == "Y" and v.get("usable") == "Y":
            passing.append(c)
    passing.sort(key=lambda x: (-float(x["ncr"]), -float(x["harm"])))
    return passing


def phase_tier3a_init(workers: int = 28) -> None:
    ds_cfg = load_deepseek_cfg()
    surv = json.loads((CACHE_DIR / "twosided_t12_survivors.json").read_text(encoding="utf-8"))
    flat_segs = surv["flat_segs"]
    legal_grid = surv["legal_grid"]

    tasks = [(i, flat_segs[i], legal_grid[i]) for i in range(len(flat_segs))]
    audit_map = run_tier3a_batch(tasks, CACHE_DIR / "twosided_tier3a_init_audit.jsonl", ds_cfg, workers=workers)

    init_sel: Dict[str, List[Dict[str, Any]]] = {}
    retry_items: List[Dict[str, Any]] = []
    for i, orig in enumerate(flat_segs):
        cands = legal_grid[i]
        ranked = pick_ranked_winners(cands, audit_map.get(i))
        init_sel[str(i)] = ranked
        if not ranked:
            retry_items.append(
                {
                    "seg_idx": i,
                    "text": orig,
                    "cause": "t12_empty" if not cands else "tier3a_all_rejected",
                    "existing_cands": [c["text"] for c in cands],
                }
            )

    (CACHE_DIR / "twosided_tier3a_init_selections.json").write_text(
        json.dumps(init_sel, ensure_ascii=False), encoding="utf-8"
    )
    (CACHE_DIR / "twosided_retry_needed.json").write_text(
        json.dumps({"n_total_segments": len(flat_segs), "n_retry_needed": len(retry_items), "items": retry_items}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[twosided tier3a_init] passed={len(flat_segs)-len(retry_items)}/{len(flat_segs)} "
        f"({(len(flat_segs)-len(retry_items))/len(flat_segs)*100:.1f}%), retry_needed={len(retry_items)}",
        flush=True,
    )


def phase_mlx_retry() -> None:
    import mlx.core as mx
    from fast_decoupled_eval import fast_batch_generate_units
    from mlx_lm import load
    from segment_decoder import DEFAULT_BASE_MODEL

    out_p = CACHE_DIR / "twosided_retry_raw_mlx.json"
    if out_p.exists():
        print(f"[twosided mlx_retry] cached -> {out_p}", flush=True)
        return
    need = json.loads((CACHE_DIR / "twosided_retry_needed.json").read_text(encoding="utf-8"))
    items = need["items"]
    if not items:
        out_p.write_text(json.dumps({"items": [], "mlx_wall_sec": 0.0}), encoding="utf-8")
        return

    if mx.metal.is_available():
        mx.set_wired_limit(12 * 1024**3)
    mx.random.seed(20261127)
    v2_adapter = P2 / "checkpoints" / "exp_en_quant_multidomain_3k" / "adapter_best"
    model, tokenizer = load(str(DEFAULT_BASE_MODEL), adapter_path=str(v2_adapter))
    t0 = time.time()
    grid, tok = fast_batch_generate_units(
        model, tokenizer, [x["text"] for x in items], RETRY_TEMPS, top_p=0.90, batch_size=32, label="twosided_3t_retry"
    )
    elapsed = round(time.time() - t0, 2)
    out_items = [{**it, "raw_cands": cands} for it, cands in zip(items, grid)]
    out_p.write_text(json.dumps({"mlx_wall_sec": elapsed, "tokens": tok, "items": out_items}, ensure_ascii=False), encoding="utf-8")
    print(f"[twosided mlx_retry] {len(items)}x3 done in {elapsed}s", flush=True)
    del model, tokenizer
    mx.clear_cache()
    gc.collect()


def phase_filter_retry() -> None:
    out_p = CACHE_DIR / "twosided_retry_t12.json"
    if out_p.exists():
        print(f"[twosided filter_retry] cached -> {out_p}", flush=True)
        return
    raw = json.loads((CACHE_DIR / "twosided_retry_raw_mlx.json").read_text(encoding="utf-8"))
    items = raw["items"]
    if not items:
        out_p.write_text(json.dumps({"items": []}), encoding="utf-8")
        return
    legal = filter_cands_t12(
        [x["text"] for x in items],
        [x["raw_cands"] for x in items],
        [set(x.get("existing_cands", [])) for x in items],
    )
    out_items = [{"seg_idx": x["seg_idx"], "text": x["text"], "t12_cands": c} for x, c in zip(items, legal)]
    out_p.write_text(json.dumps({"items": out_items}, ensure_ascii=False), encoding="utf-8")
    print(f"[twosided filter_retry] {sum(1 for x in legal if x)}/{len(items)} segs got T12 retry cands", flush=True)


def phase_finalize(workers: int = 28) -> None:
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    ds_cfg = load_deepseek_cfg()
    items_para = load_human_items()
    surv = json.loads((CACHE_DIR / "twosided_t12_survivors.json").read_text(encoding="utf-8"))
    init_sel: Dict[str, List[Dict[str, Any]]] = json.loads(
        (CACHE_DIR / "twosided_tier3a_init_selections.json").read_text(encoding="utf-8")
    )
    retry_t12 = json.loads((CACHE_DIR / "twosided_retry_t12.json").read_text(encoding="utf-8"))["items"]

    # Tier 3a on retry candidates
    r_tasks = [(int(x["seg_idx"]), x["text"], x["t12_cands"]) for x in retry_t12]
    r_audit = run_tier3a_batch(r_tasks, CACHE_DIR / "twosided_tier3a_retry_audit.jsonl", ds_cfg, workers=workers)

    ranked_by_seg: Dict[int, List[Dict[str, Any]]] = {int(k): v for k, v in init_sel.items()}
    n_retry_recovered = 0
    for x in retry_t12:
        si = int(x["seg_idx"])
        win = pick_ranked_winners(x["t12_cands"], r_audit.get(si))
        if win:
            ranked_by_seg[si] = win
            n_retry_recovered += 1

    flat_segs = surv["flat_segs"]
    spans = surv["spans"]
    chosen_segs = [ranked_by_seg[i][0]["text"] if ranked_by_seg.get(i) else flat_segs[i] for i in range(len(flat_segs))]
    fb_flags = [not bool(ranked_by_seg.get(i)) for i in range(len(flat_segs))]

    # Tier 3b paragraph-level cross-sentence audit (390 calls)
    t3b_cache_p = CACHE_DIR / "twosided_tier3b_audit.jsonl"
    t3b_map: Dict[int, Dict[str, Any]] = {}
    if t3b_cache_p.exists():
        for ln in t3b_cache_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("api_ok"):
                    t3b_map[int(r["para_idx"])] = r

    todo_p = [p_i for p_i in range(len(items_para)) if p_i not in t3b_map]
    print(f"[twosided tier3b] total={len(items_para)} cached={len(t3b_map)} todo={len(todo_p)}", flush=True)
    lock = threading.Lock()
    if todo_p:
        def _w3b(p_i: int) -> Dict[str, Any]:
            st, ed = spans[p_i]
            res = call_deepseek_tier3b(items_para[p_i]["input_text"], chosen_segs[st:ed], ds_cfg)
            return {"para_idx": p_i, **res}

        with t3b_cache_p.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                for rec in ex.map(_w3b, todo_p):
                    with lock:
                        if rec.get("api_ok"):
                            t3b_map[int(rec["para_idx"])] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()

    # Apply Tier-3b single-segment substitution/rollback + v2.1 safety lock
    econ_out, md_out = [], []
    t3b_flagged = 0
    t3b_repaired_segs = 0
    para_locks = 0
    tot_fb = 0
    for p_i, p_item in enumerate(items_para):
        st, ed = spans[p_i]
        orig_p = p_item["input_text"]
        segs_p = list(chosen_segs[st:ed])
        fbs_p = list(fb_flags[st:ed])
        v3b = t3b_map.get(p_i, {"ok": True, "bad_indices": []})
        if not v3b.get("ok", True) and v3b.get("bad_indices"):
            t3b_flagged += 1
            for b_1 in v3b["bad_indices"]:
                loc = b_1 - 1
                g_i = st + loc
                cands_i = ranked_by_seg.get(g_i, [])
                if len(cands_i) >= 2:
                    segs_p[loc] = cands_i[1]["text"]
                else:
                    segs_p[loc] = flat_segs[g_i]
                    fbs_p[loc] = True
                t3b_repaired_segs += 1
            # Re-audit once if substituted runner-up; if still flagged, roll back flagged to source
            re_v = call_deepseek_tier3b(orig_p, segs_p, ds_cfg)
            if not re_v.get("ok", True) and re_v.get("bad_indices"):
                for b_1 in re_v["bad_indices"]:
                    loc = b_1 - 1
                    segs_p[loc] = flat_segs[st + loc]
                    fbs_p[loc] = True

        joined = " ".join(segs_p).strip()
        locked = False
        if not audit_econ_rewrite(orig_p, joined, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
            repaired = list(segs_p)
            for loc in range(ed - st):
                repaired[loc] = flat_segs[st + loc]
                fbs_p[loc] = True
                if audit_econ_rewrite(orig_p, " ".join(repaired), forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
                    joined = " ".join(repaired).strip()
                    break
            else:
                joined = orig_p
                locked = True
                para_locks += 1

        n_fb = sum(1 for f in fbs_p if f)
        tot_fb += n_fb
        rec = {
            "eval_id": p_item["eval_id"],
            "subset": p_item["subset"],
            "discipline": p_item["discipline"],
            "input_text": orig_p,
            "output_text": joined,
            "meta": {
                "mode": "ours_three_tier",
                "n_segments": ed - st,
                "n_fallback_segments": n_fb,
                "para_safety_locked": locked,
                "net_change_rate": compute_net_change_rate(orig_p, joined),
            },
        }
        if p_item["bench"] == "econ":
            econ_out.append(rec)
        else:
            md_out.append(rec)

    save_jsonl(GEN_DIR / "twosided_human_econ_ours_three_tier.jsonl", econ_out)
    save_jsonl(GEN_DIR / "twosided_human_md_ours_three_tier.jsonl", md_out)
    stats = {
        "n_econ": len(econ_out),
        "n_md": len(md_out),
        "n_total_segments": len(flat_segs),
        "n_retry_recovered": n_retry_recovered,
        "t3b_flagged_paras": t3b_flagged,
        "t3b_repaired_segs": t3b_repaired_segs,
        "fallback_segments": tot_fb,
        "segment_fallback_rate": round(tot_fb / max(len(flat_segs), 1), 4),
        "para_locks": para_locks,
        "econ_mean_ncr": round(sum(r["meta"]["net_change_rate"] for r in econ_out) / len(econ_out), 4),
        "md_mean_ncr": round(sum(r["meta"]["net_change_rate"] for r in md_out) / len(md_out), 4),
    }
    (TT_DIR / "results" / "twosided_human_three_tier_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print(f"[twosided finalize DONE] {json.dumps(stats)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=("filter_init", "tier3a_init", "mlx_retry", "filter_retry", "finalize"),
        required=True,
    )
    parser.add_argument("--workers", type=int, default=28)
    args = parser.parse_args()
    if args.phase == "filter_init":
        phase_filter_init()
    elif args.phase == "tier3a_init":
        phase_tier3a_init(workers=args.workers)
    elif args.phase == "mlx_retry":
        phase_mlx_retry()
    elif args.phase == "filter_retry":
        phase_filter_retry()
    elif args.phase == "finalize":
        phase_finalize(workers=args.workers)


if __name__ == "__main__":
    main()
