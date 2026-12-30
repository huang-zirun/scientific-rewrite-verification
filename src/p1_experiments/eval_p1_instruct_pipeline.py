#!/usr/bin/env python3
"""Stage 2 (Academic DeBERTa) + Stage 3a/3b (Read-Only DeepSeek Critic) + Gemini Judge
for P1-1 Matched `Qwen3-4B-Instruct` LoRA candidate pools.

Produces:
  - p1_experiments/instruct_lora/generations/{econ,md}_instruct_wo_critic.jsonl
  - p1_experiments/instruct_lora/generations/{econ,md}_instruct_full.jsonl
  - p1_experiments/instruct_lora/generations/twosided_human_{econ,md}_instruct_wo_critic.jsonl
  - p1_experiments/instruct_lora/judge_cache_instruct_lora.jsonl
  - p1_experiments/instruct_lora/results/p1_instruct_pipeline_summary.json

Uses the EXACT same Stage 1 rules, Stage 2 `academic_deberta_verifier_best` (tau_ent=0.50),
Stage 3a/3b read-only DeepSeek-V4.1-Flash prompts, and Gemini-4-Neon-Medium judge as `Ours (Full)`.
Run with `./.venv/bin/python`.
"""
from __future__ import annotations

import concurrent.futures
import gc
import hashlib
import json
import os
import sys
import threading
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
V1_MOD = ROOT / "supporting" / "econ_hip_v1" / "src" / "modeling"
AV_CKPT = ROOT / "supporting" / "deberta_verifier" / "checkpoints" / "academic_deberta_verifier_best"
SKILL_SCRIPTS = ROOT / "src" / "verifiers"
EXP24 = ROOT / "data" / "results"
TT_SRC = EXP24 / "three_tier" / "src"
BL_SRC = EXP24 / "baselines" / "src"
P1_INST = EXP24 / "p1_experiments" / "instruct_lora"
CFG_PATH = ROOT / "config.json"

for p in (V1_MOD, SKILL_SCRIPTS, TT_SRC, BL_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from phase1_tier3a_select import call_deepseek_tier3a, has_new_raw_latex  # noqa: E402
from phase3_finalize_three_tier import call_deepseek_tier3b  # noqa: E402
from run_full465_gemini_judge import (  # noqa: E402
    JUDGE_PROMPT_TEMPLATE,
    MODEL_ID,
    call_judge_agy,
    seed_existing_annotation_cache,
)
from tier1_symbolic_en import check_tier1_segment, compute_net_change_rate  # noqa: E402


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def pair_sha1(s: str, r: str) -> str:
    return hashlib.sha1((s.strip() + "\n<SEP>\n" + r.strip()).encode("utf-8")).hexdigest()


def rhu(k: int, n: int) -> float:
    return float((Decimal(k * 100) / Decimal(max(n, 1))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def save_jsonl(p: Path, rows: List[Dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    tmp.replace(p)


@torch.no_grad()
def score_stage2_pairs(pairs: Dict[str, Tuple[str, str]], cache_p: Path) -> Dict[str, List[float]]:
    cache: Dict[str, List[float]] = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    todo = [(k, v[0], v[1]) for k, v in pairs.items() if k not in cache]
    print(f"[P1-1 Stage 2] total={len(pairs)} cached={len(cache)} todo={len(todo)}", flush=True)
    if not todo:
        return cache

    device = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
    tok = AutoTokenizer.from_pretrained(str(AV_CKPT), local_files_only=True)
    mod = AutoModelForSequenceClassification.from_pretrained(str(AV_CKPT), local_files_only=True).to(device).eval()

    def score_dir(prems: List[str], hyps: List[str]) -> List[float]:
        out: List[float] = []
        for st in range(0, len(prems), 32):
            enc = tok(prems[st : st + 32], hyps[st : st + 32], truncation=True, max_length=240, padding=True, return_tensors="pt").to(device)
            if device == "mps":
                with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                    logits = mod(**enc).logits
            else:
                logits = mod(**enc).logits
            out.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
        return out

    t0 = time.time()
    for st in range(0, len(todo), 1000):
        chunk = todo[st : st + 1000]
        srcs = [x[1] for x in chunk]
        cnds = [x[2] for x in chunk]
        pf = score_dir(srcs, cnds)
        pb = score_dir(cnds, srcs)
        for (k, _, _), f, b in zip(chunk, pf, pb):
            h = (2.0 * f * b / (f + b)) if (f + b) > 0 else 0.0
            cache[k] = [round(f, 5), round(b, 5), round(h, 5)]
        tmp = cache_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(cache_p)
        if device == "mps":
            torch.mps.empty_cache()
        print(f"  [Stage 2] {min(st+1000, len(todo))}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)

    del mod, tok
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return cache


def run_stage1_and_stage2() -> Dict[str, Any]:
    cand_dir = P1_INST / "raw_segment_cands"
    gen_dir = P1_INST / "generations"
    cache_dir = P1_INST / "cache"
    gen_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    cal = json.loads((AV_CKPT / "calibration_config.json").read_text(encoding="utf-8"))
    tf, tb, th = float(cal["min_forward_prob"]), float(cal["min_backward_prob"]), float(cal["min_harmonic_score"])

    tags = [
        ("econ", "econ_instruct", "econ_instruct_wo_critic.jsonl"),
        ("md", "md_instruct", "md_instruct_wo_critic.jsonl"),
        ("twosided_econ", "twosided_human_econ_instruct", "twosided_human_econ_instruct_wo_critic.jsonl"),
        ("twosided_md", "twosided_human_md_instruct", "twosided_human_md_instruct_wo_critic.jsonl"),
    ]
    raw_loaded: Dict[str, Dict[str, Any]] = {}
    t1_filtered: Dict[str, List[List[Dict[str, Any]]]] = {}
    all_pairs: Dict[str, Tuple[str, str]] = {}

    for key, cand_tag, _ in tags:
        cp = cand_dir / f"{cand_tag}_seg_cands.json"
        if not cp.exists():
            continue
        raw = json.loads(cp.read_text(encoding="utf-8"))
        raw_loaded[key] = raw
        seg_t1: List[List[Dict[str, Any]]] = []
        for s_orig, cands in zip(raw["flat_segs"], raw["cand_grid"]):
            seen = set()
            kept = []
            for c in cands:
                c_s = (c or "").strip()
                if not c_s or c_s == s_orig.strip() or c_s in seen:
                    continue
                seen.add(c_s)
                if has_new_raw_latex(s_orig, c_s):
                    continue
                chk = check_tier1_segment(s_orig, c_s, min_len_ratio=0.70, max_len_ratio=1.32, strict_acronyms=False, forbid_ai_cliches=True)
                ncr = compute_net_change_rate(s_orig, c_s)
                if chk["passed"] and ncr >= 0.08:
                    pk = pair_sha1(s_orig, c_s)
                    all_pairs[pk] = (s_orig, c_s)
                    kept.append({"cand": c_s, "ncr": round(ncr, 5), "pk": pk})
            seg_t1.append(kept)
        t1_filtered[key] = seg_t1

    t2_scores = score_stage2_pairs(all_pairs, cache_dir / "stage2_deberta_cache.json")

    survivors_by_key: Dict[str, Any] = {}
    for key, cand_tag, out_fname in tags:
        if key not in raw_loaded:
            continue
        raw = raw_loaded[key]
        seg_surv: List[List[Dict[str, Any]]] = []
        wo_rows: List[Dict[str, Any]] = []
        n_fb = 0
        for s_orig, t1_list in zip(raw["flat_segs"], t1_filtered[key]):
            ok_list = []
            for item in t1_list:
                pf, pb, ph = t2_scores[item["pk"]]
                if pf >= tf and pb >= tb and ph >= th:
                    ok_list.append({**item, "pf": pf, "pb": pb, "ph": ph, "score": item["ncr"] + 0.15 * ph})
            ok_list.sort(key=lambda x: x["score"], reverse=True)
            seg_surv.append(ok_list)

        for p_idx, ((st, ed), meta) in enumerate(zip(raw["spans"], raw["meta_rows"])):
            orig_segs = raw["flat_segs"][st:ed]
            orig_para = " ".join(orig_segs)
            chosen_segs = []
            p_fb = 0
            for si in range(st, ed):
                if seg_surv[si]:
                    chosen_segs.append(seg_surv[si][0]["cand"])
                else:
                    chosen_segs.append(raw["flat_segs"][si])
                    p_fb += 1
                    n_fb += 1
            out_para = " ".join(chosen_segs)
            if not audit_econ_rewrite(orig_para, out_para, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
                out_para = orig_para
            wo_rows.append({
                "eval_id": meta["eval_id"],
                "discipline": meta["discipline"],
                "subset": meta["subset"],
                "input_text": orig_para,
                "output_text": out_para,
                "meta": {"mode": "instruct_wo_critic", "n_segments": ed - st, "n_fallback_segments": p_fb},
            })
        save_jsonl(gen_dir / out_fname, wo_rows)
        print(f"[P1-1 Stage 1+2] {key}: saved {out_fname} ({len(wo_rows)} paras, unit_fb={n_fb}/{len(raw['flat_segs'])})", flush=True)
        survivors_by_key[key] = {"raw": raw, "seg_surv": seg_surv}
    return survivors_by_key


def run_stage3_critic_and_judge(survivors_by_key: Dict[str, Any]) -> None:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    ds_cfg = cfg["llm"]["providers"]["deepseek"]
    cache_dir = P1_INST / "cache"
    gen_dir = P1_INST / "generations"

    for pref in ("econ", "md"):
        out_p = gen_dir / f"{pref}_instruct_full.jsonl"
        if out_p.exists():
            print(f"[P1-1 Stage 3] Cached {out_p.name}", flush=True)
            continue
        raw = survivors_by_key[pref]["raw"]
        seg_surv = survivors_by_key[pref]["seg_surv"]

        # Stage 3a sentence selection (concurrent DeepSeek-V4.1-Flash read-only)
        t3a_cache_p = cache_dir / f"{pref}_instruct_t3a_cache.jsonl"
        t3a_cache: Dict[str, Dict[str, Any]] = {}
        if t3a_cache_p.exists():
            for r in load_jsonl(t3a_cache_p):
                if r.get("api_ok"):
                    t3a_cache[r["seg_key"]] = r

        lock = threading.Lock()
        todo_3a = []
        for si, (s_orig, surv) in enumerate(zip(raw["flat_segs"], seg_surv)):
            if not surv:
                continue
            cands_txt = [x["cand"] for x in surv]
            sk = sha1(s_orig + "\n||\n" + "\n|\n".join(cands_txt))
            if sk not in t3a_cache:
                todo_3a.append((si, sk, s_orig, cands_txt))

        print(f"[P1-1 Stage 3a {pref}] total_nonempty={sum(1 for x in seg_surv if x)} cached={len(t3a_cache)} todo={len(todo_3a)}", flush=True)

        def worker_3a(job: Tuple[int, str, str, List[str]]) -> None:
            si, sk, s_orig, cands_txt = job
            res = call_deepseek_tier3a(s_orig, [{"text": c} for c in cands_txt], ds_cfg)
            rec = {"seg_idx": si, "seg_key": sk, "verdicts": res.get("verdicts", {}), "api_ok": bool(res.get("api_ok", False))}
            with lock:
                t3a_cache[sk] = rec
                with t3a_cache_p.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if todo_3a:
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                futs = [ex.submit(worker_3a, j) for j in todo_3a]
                done = 0
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
                    done += 1
                    if done % 100 == 0 or done == len(todo_3a):
                        print(f"  [Stage 3a {pref}] {done}/{len(todo_3a)}", flush=True)

        # Pick highest-R passing candidates per unit (keeping runner-ups for Stage 3b)
        ranked_passing: List[List[str]] = []
        for si, (s_orig, surv) in enumerate(zip(raw["flat_segs"], seg_surv)):
            if not surv:
                ranked_passing.append([])
                continue
            cands_txt = [x["cand"] for x in surv]
            sk = sha1(s_orig + "\n||\n" + "\n|\n".join(cands_txt))
            res_map = t3a_cache.get(sk, {}).get("verdicts", {})
            passed = []
            for ci, item in enumerate(surv, 1):
                vr = res_map.get(f"C{ci}", {})
                if vr.get("faithful") == "Y" and vr.get("usable") == "Y":
                    passed.append(item)
            passed.sort(key=lambda x: x["ncr"], reverse=True)
            ranked_passing.append([x["cand"] for x in passed])

        # Stage 3b paragraph coherence audit
        t3b_cache_p = cache_dir / f"{pref}_instruct_t3b_cache.jsonl"
        t3b_cache: Dict[str, Dict[str, Any]] = {}
        if t3b_cache_p.exists():
            for r in load_jsonl(t3b_cache_p):
                if r.get("api_ok", True):
                    t3b_cache[r["para_key"]] = r

        para_drafts: List[Dict[str, Any]] = []
        todo_3b = []
        for p_idx, ((st, ed), meta) in enumerate(zip(raw["spans"], raw["meta_rows"])):
            orig_segs = raw["flat_segs"][st:ed]
            chosen = [ranked_passing[si][0] if ranked_passing[si] else raw["flat_segs"][si] for si in range(st, ed)]
            orig_para = " ".join(orig_segs)
            pk = sha1(orig_para + "\n===3B===\n" + "\n".join(chosen))
            para_drafts.append({"st": st, "ed": ed, "meta": meta, "orig_segs": orig_segs, "chosen": chosen, "orig_para": orig_para, "pk": pk})
            if pk not in t3b_cache:
                todo_3b.append((p_idx, pk, orig_para, chosen))

        print(f"[P1-1 Stage 3b {pref}] todo={len(todo_3b)}", flush=True)

        def worker_3b(job: Tuple[int, str, str, List[str]]) -> None:
            p_idx, pk, orig_para, chosen = job
            res = call_deepseek_tier3b(orig_para, chosen, ds_cfg)
            rec = {"para_idx": p_idx, "para_key": pk, **res}
            with lock:
                t3b_cache[pk] = rec
                with t3b_cache_p.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if todo_3b:
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                for fut in concurrent.futures.as_completed([ex.submit(worker_3b, j) for j in todo_3b]):
                    fut.result()

        # Assemble final Stage 3b outputs (runner-up or rollback for bad_indices + final I_inv safety lock)
        final_rows = []
        n_fb_total = 0
        for pd in para_drafts:
            st, ed = pd["st"], pd["ed"]
            chosen = list(pd["chosen"])
            r3b = t3b_cache.get(pd["pk"], {"ok": True, "bad_indices": []})
            if not r3b.get("ok", True):
                for b_idx in r3b.get("bad_indices", []):
                    si = st + (b_idx - 1)
                    if 0 <= b_idx - 1 < len(chosen):
                        if len(ranked_passing[si]) >= 2:
                            chosen[b_idx - 1] = ranked_passing[si][1]
                        else:
                            chosen[b_idx - 1] = raw["flat_segs"][si]
            out_para = " ".join(chosen)
            if not audit_econ_rewrite(pd["orig_para"], out_para, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
                out_para = pd["orig_para"]
                chosen = list(pd["orig_segs"])
            n_fb = sum(1 for a, b in zip(pd["orig_segs"], chosen) if a.strip() == b.strip())
            n_fb_total += n_fb
            final_rows.append({
                "eval_id": pd["meta"]["eval_id"],
                "discipline": pd["meta"]["discipline"],
                "subset": pd["meta"]["subset"],
                "input_text": pd["orig_para"],
                "output_text": out_para,
                "meta": {"mode": "instruct_full", "n_segments": ed - st, "n_fallback_segments": n_fb, "tier3b_flagged": not r3b.get("ok", True)},
            })
        save_jsonl(out_p, final_rows)
        print(f"[P1-1 Stage 3 DONE {pref}] saved {out_p.name} ({len(final_rows)} paras, unit_fb={n_fb_total}/{len(raw['flat_segs'])})", flush=True)

    # External Gemini Judge on all 3 Instruct-LoRA systems across 465 paragraphs
    jcache_p = P1_INST / "judge_cache_instruct_lora.jsonl"
    jcache = seed_existing_annotation_cache()
    if jcache_p.exists():
        for r in load_jsonl(jcache_p):
            if r.get("api_ok") and r.get("pair_sha1"):
                jcache[r["pair_sha1"]] = r

    todo_j: Dict[str, Tuple[str, str]] = {}
    for pref in ("econ", "md"):
        for mode in ("instruct_lora_only", "instruct_wo_critic", "instruct_full"):
            p = gen_dir / f"{pref}_{mode}.jsonl"
            if not p.exists():
                continue
            for r in load_jsonl(p):
                pk = pair_sha1(r["input_text"], r["output_text"])
                if pk not in jcache:
                    todo_j[pk] = (r["input_text"], r["output_text"])

    print(f"[P1-1 Gemini Judge] todo={len(todo_j)}", flush=True)
    jlock = threading.Lock()

    def worker_j(item: Tuple[str, Tuple[str, str]]) -> None:
        pk, (src, rew) = item
        prompt = JUDGE_PROMPT_TEMPLATE.format(source=src, rewrite=rew)
        rec = {"pair_sha1": pk, "api_ok": False, "FAITHFUL": "ERR", "USABLE": "ERR"}
        for att in range(1, 7):
            try:
                verdict, meta = call_judge_agy(prompt, model=MODEL_ID)
                rec = {"pair_sha1": pk, "api_ok": True, "attempts": att, **verdict, **meta}
                break
            except Exception as exc:
                rec["api_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                time.sleep(min(3.0 * att, 15.0))
        with jlock:
            if rec["api_ok"]:
                jcache[pk] = rec
            with jcache_p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if todo_j:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            done = 0
            for fut in concurrent.futures.as_completed([ex.submit(worker_j, it) for it in todo_j.items()]):
                fut.result()
                done += 1
                if done % 100 == 0 or done == len(todo_j):
                    print(f"  [Gemini Judge] {done}/{len(todo_j)}", flush=True)

    # Quick summary
    out_sum: Dict[str, Any] = {}
    for pref in ("econ", "md"):
        out_sum[pref] = {}
        for mode in ("instruct_lora_only", "instruct_wo_critic", "instruct_full"):
            p = gen_dir / f"{pref}_{mode}.jsonl"
            if not p.exists():
                continue
            rows = load_jsonl(p)
            n = len(rows)
            z = sum(1 for r in rows if audit_econ_rewrite(r["input_text"], r["output_text"], forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption)
            edits = [compute_net_change_rate(r["input_text"], r["output_text"]) * 100 for r in rows]
            jf = sum(1 for r in rows if jcache.get(pair_sha1(r["input_text"], r["output_text"]), {}).get("FAITHFUL") == "Y")
            ju = sum(1 for r in rows if jcache.get(pair_sha1(r["input_text"], r["output_text"]), {}).get("USABLE") == "Y")
            out_sum[pref][mode] = {
                "n": n,
                "rule_pass_pct": rhu(z, n),
                "mean_edit_pct": round(float(np.mean(edits)), 1),
                "judge_faith_pct": rhu(jf, n),
                "judge_usab_pct": rhu(ju, n),
            }
    res_p = P1_INST / "main" / "p1_instruct_pipeline_summary.json"
    res_p.parent.mkdir(parents=True, exist_ok=True)
    res_p.write_text(json.dumps(out_sum, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[P1-1 Summary] {json.dumps(out_sum, indent=2)}", flush=True)


def main() -> None:
    surv = run_stage1_and_stage2()
    run_stage3_critic_and_judge(surv)


if __name__ == "__main__":
    main()
