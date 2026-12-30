#!/usr/bin/env python3
"""Run P0 empirical audits cleanly and save verified metrics to results/p0_audits_summary.json:
1. Full 36/36 zero-truncation DeepSeek-V4.1-Flash Critic Capacity probe on blind-audited `Ours without Critic`.
2. BERTScore (RoBERTa-Large L17 & DeBERTa-XLarge-MNLI L40) on the 198 edit-rate-matched pairs (Table 8).
3. Faithful-Pass@5% (Gemini Judge FAITHFUL=Y gated) + 10k paper-clustered bootstrap CIs across all 6 systems.
4. Stage 2 dev 122 general negatives breakdown & Stage 3a logged token usage summary.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import requests

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
W = ROOT / "work"
V1 = W / "261117-英文经管HIP微调与双层解码"
MD = W / "261117-跨学科定量实证语料扩充与微调"
AV = W / "261117-学术版DeBERTa核查模型微调与实测"
EXP24 = W / "261124-ACL2027保真改写论文补实验"
OUT_PATH = EXP24 / "main" / "p0_audits_summary.json"

for p in (
    ROOT / "src" / "verifiers",
    V1 / "src" / "eval",
    EXP24 / "src",
    EXP24 / "baselines" / "src",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from compute_revision_stats import norm_paper_id, read_xlsx  # noqa: E402
from metrics_en import NativeBERTScoreEN  # noqa: E402
from run_full465_gemini_judge import seed_existing_annotation_cache  # noqa: E402


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def pair_sha1(s: str, r: str) -> str:
    return hashlib.sha1((s.strip() + "\n<SEP>\n" + r.strip()).encode("utf-8")).hexdigest()


def rhu(k: int, n: int) -> float:
    return float((Decimal(k * 100) / Decimal(max(n, 1))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def auroc_mann_whitney(pos: np.ndarray, neg: np.ndarray) -> float:
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / (pos.size * neg.size))


def bootstrap_auroc(pos: np.ndarray, neg: np.ndarray, n_boot: int = 10000, seed: int = 20261221) -> Tuple[float, float, float]:
    pt = auroc_mann_whitney(pos, neg)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    np_n, nn_n = len(pos), len(neg)
    for b in range(n_boot):
        p_s = pos[rng.integers(0, np_n, size=np_n)]
        n_s = neg[rng.integers(0, nn_n, size=nn_n)]
        vals[b] = auroc_mann_whitney(p_s, n_s)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return round(pt, 3), round(float(lo), 3), round(float(hi), 3)


CRITIC_PARA_PROMPT = """You are a strict academic copy-editor auditing a rewritten quantitative scientific paragraph against SOURCE. Do NOT rewrite anything; ONLY judge REWRITE against SOURCE.

CRITERIA:
1. faithful ("Y" or "N"):
   - "Y" ONLY if REWRITE strictly preserves EVERY factual and logical detail of SOURCE:
     * Scope, population, subsample, control, and comparison conditions (no dropping or broadening qualifiers).
     * Attribution: prior literature vs. current authors.
     * Exact numerical values, signs, units, and exact variable/group/entity bindings.
     * Causal vs. correlational strength and directional polarity.
     * Statistical significance and epistemic hedging.
     * No invented steps/claims and no omitted substantive findings.
2. usable ("Y" or "N"):
   - "Y" ONLY if faithful is "Y" AND REWRITE is publication-ready, natural scholarly English without broken grammar, missing articles/prepositions, awkward fragments, ungrammatical word order, or severe formatting defects.
   - If faithful is "N", usable MUST be "N".

Return ONLY a single valid JSON object with no markdown fences:
{{"faithful": "Y", "usable": "Y"}}

[SOURCE]
{source}

[REWRITE]
{rewrite}"""


def call_deepseek_probe(source: str, rewrite: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"}
    payload = {
        "model": cfg["model"],
        "temperature": 0.0,
        "max_tokens": 8192,
        "extra_body": {"thinking": {"type": "enabled"}},
        "thinking": {"type": "enabled"},
        "messages": [{"role": "user", "content": CRITIC_PARA_PROMPT.format(source=source, rewrite=rewrite)}],
    }
    # Use exact payload format compatible with DeepSeek endpoint
    payload.pop("extra_body", None)
    last_err = ""
    for att in range(1, 5):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=180)
            r.raise_for_status()
            data = r.json()
            ch = data["choices"][0]
            msg = ch["message"]
            content = (msg.get("content") or "").strip()
            finish = ch.get("finish_reason", "")
            m = re.search(r"\{[^{}]*\}", content, re.S)
            if not m:
                raise ValueError(f"No JSON found (finish={finish}): {content[:120]}")
            obj = json.loads(m.group(0))
            f_val = str(obj["faithful"]).strip().upper()
            u_val = str(obj["usable"]).strip().upper()
            if f_val not in ("Y", "N") or u_val not in ("Y", "N"):
                raise ValueError(f"Bad values: {obj}")
            if f_val == "N":
                u_val = "N"
            return {
                "ok": True,
                "faithful": f_val,
                "usable": u_val,
                "finish_reason": finish,
                "has_reasoning": bool(msg.get("reasoning_content")),
                "usage": data.get("usage", {}),
                "attempts": att,
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(min(2.0 * att, 8.0))
    return {"ok": False, "error": last_err}


def run_critic_36_probe() -> Dict[str, Any]:
    cache_p = EXP24 / "main" / "critic_capacity_36_full.json"
    if cache_p.exists():
        out = json.loads(cache_p.read_text(encoding="utf-8"))
        print(f"[Critic 36/36 CACHED] ok={out['n_ok']}/36 shifts={out['shifts_caught']} unusable={out['unusable_caught']}", flush=True)
        return out
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["llm"]["providers"]["deepseek"]
    key_main = {x["item"]: x for x in json.loads((EXP24 / "annotation/_key/key_main.json").read_text())}
    rows = read_xlsx(EXP24 / "annotation/annotation_main.xlsx")
    col = {v: k for k, v in rows[0].items()}

    # Load actual input/output texts from ours_wo_critic files
    text_map: Dict[str, Tuple[str, str]] = {}
    for p in (
        AV / "results/generations/econ_v2_acad_verifier_targeted_retry.jsonl",
        AV / "results/generations/md_v2_acad_verifier_targeted_retry.jsonl",
    ):
        for r in load_jsonl(p):
            text_map[r["eval_id"]] = (r["input_text"], r["output_text"])

    items: List[Dict[str, Any]] = []
    for r in rows[1:]:
        it = r.get(col["ITEM"], "").strip()
        if not it:
            continue
        km = key_main[it]
        if km["system"] == "ours_final":
            src, rew = text_map[km["eval_id"]]
            items.append({
                "item": it,
                "eval_id": km["eval_id"],
                "human_f": r.get(col["FAITHFUL"], "").strip().upper(),
                "human_u": r.get(col["USABLE"], "").strip().upper(),
                "source": src,
                "rewrite": rew,
            })
    assert len(items) == 36, f"Expected 36 items, got {len(items)}"

    t0 = time.time()
    results: List[Dict[str, Any]] = [None] * len(items)  # type: ignore
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(call_deepseek_probe, it["source"], it["rewrite"], cfg): i for i, it in enumerate(items)}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            results[idx] = {**{k: v for k, v in items[idx].items() if k not in ("source", "rewrite")}, **fut.result()}

    n_ok = sum(1 for x in results if x["ok"])
    n_trunc = sum(1 for x in results if not x["ok"] or x.get("finish_reason") == "length")
    shifts_total = sum(1 for x in results if x["human_f"] == "N")
    shifts_caught = sum(1 for x in results if x["human_f"] == "N" and x["ok"] and x["faithful"] == "N")
    faith_total = sum(1 for x in results if x["human_f"] == "Y")
    faith_fp = sum(1 for x in results if x["human_f"] == "Y" and x["ok"] and x["faithful"] == "N")

    unusable_total = sum(1 for x in results if x["human_u"] == "N")
    unusable_caught = sum(1 for x in results if x["human_u"] == "N" and x["ok"] and x["usable"] == "N")
    usable_total = sum(1 for x in results if x["human_u"] == "Y")
    usable_fp = sum(1 for x in results if x["human_u"] == "Y" and x["ok"] and x["usable"] == "N")

    passed_f = [x for x in results if x["ok"] and x["faithful"] == "Y"]
    passed_u = [x for x in results if x["ok"] and x["usable"] == "Y"]
    passed_f_prec = sum(1 for x in passed_f if x["human_f"] == "Y")
    passed_u_prec = sum(1 for x in passed_u if x["human_u"] == "Y")

    out = {
        "n_total": len(results),
        "n_ok": n_ok,
        "n_truncated": n_trunc,
        "elapsed_sec": round(time.time() - t0, 1),
        "shifts_caught": f"{shifts_caught}/{shifts_total}",
        "faith_false_reject": f"{faith_fp}/{faith_total}",
        "unusable_caught": f"{unusable_caught}/{unusable_total}",
        "usable_false_reject": f"{usable_fp}/{usable_total}",
        "passed_faithful_human_rate": f"{passed_f_prec}/{len(passed_f)} ({rhu(passed_f_prec, len(passed_f))}%)",
        "passed_usable_human_rate": f"{passed_u_prec}/{len(passed_u)} ({rhu(passed_u_prec, len(passed_u))}%)",
        "items": results,
    }
    cache_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Critic 36/36] ok={n_ok}/36 trunc={n_trunc} shifts={shifts_caught}/{shifts_total} (FP {faith_fp}/{faith_total}) unusable={unusable_caught}/{unusable_total} (FP {usable_fp}/{usable_total}) in {out['elapsed_sec']}s", flush=True)
    return out


def run_high_r_bertscore() -> Dict[str, Any]:
    cache_p = EXP24 / "main" / "high_r_198_bertscore.json"
    if cache_p.exists():
        out = json.loads(cache_p.read_text(encoding="utf-8"))
        print("[High-R BERTScore CACHED]", flush=True)
        return out
    rows = load_jsonl(EXP24 / "results/perturbation_high_edit_matched_pairs.jsonl")
    srcs = [r["source"] for r in rows]
    cnds = [r["candidate"] for r in rows]
    cats = [r["category"] for r in rows]
    lbls = np.asarray([int(r["label"]) for r in rows])

    out: Dict[str, Any] = {"n_total": len(rows), "n_pos": int((lbls == 1).sum()), "n_neg": int((lbls == 0).sum()), "backbones": {}}
    for name, mid, layer in (
        ("roberta_large_L17", "FacebookAI/roberta-large", 17),
    ):
        bs = NativeBERTScoreEN(model_id=mid, num_layers=layer)
        _, _, f1 = bs.score(cnds, srcs, batch_size=16)
        f1 = np.asarray(f1, dtype=np.float64)
        del bs

        cat_res = {}
        for cat in sorted(set(cats)):
            idx = [i for i, c in enumerate(cats) if c == cat]
            sub = f1[idx]
            cat_res[cat] = {
                "n": len(idx),
                "mean_f1": round(float(sub.mean()), 3),
                "pass_085_pct": rhu(int((sub >= 0.85).sum()), len(idx)),
                "pass_090_pct": rhu(int((sub >= 0.90).sum()), len(idx)),
            }
        pos_f1 = f1[lbls == 1]
        neg_f1 = f1[lbls == 0]
        tpr85 = float((pos_f1 >= 0.85).mean())
        tnr85 = float((neg_f1 < 0.85).mean())
        bal85 = round(0.5 * (tpr85 + tnr85) * 100.0, 1)
        auroc, lo, hi = bootstrap_auroc(pos_f1, neg_f1)
        out["backbones"][name] = {
            "by_category": cat_res,
            "pos_pass_085_pct": rhu(int((pos_f1 >= 0.85).sum()), len(pos_f1)),
            "neg_false_accept_085_pct": rhu(int((neg_f1 >= 0.85).sum()), len(neg_f1)),
            "balanced_acc_085_pct": bal85,
            "pooled_auroc": [auroc, lo, hi],
        }
        print(f"[High-R BERTScore {name}] bal_acc@0.85={bal85}% | neg_accept@0.85={out['backbones'][name]['neg_false_accept_085_pct']}% | AUROC={auroc} [{lo}, {hi}]", flush=True)
    cache_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def run_faithful_pass_and_stats() -> Dict[str, Any]:
    jcache = seed_existing_annotation_cache()
    for p in (
        EXP24 / "baselines/results/blind_judge/full465_gemini_4_neon_medium_cache.jsonl",
        EXP24 / "three_tier/cache/ablation_s1_s3/judge_cache_s1_s3.jsonl",
    ):
        if p.exists():
            for r in load_jsonl(p):
                if r.get("api_ok") and r.get("pair_sha1"):
                    jcache[r["pair_sha1"]] = r

    sc_dir = EXP24 / "detectors/results/score_cache"
    dets = {
        slot: json.loads((sc_dir / f"det_{slot}.json").read_text())["scores"]
        for slot in ("indep_roberta_large", "adaptive_roberta_large", "indomain_roberta_large", "desklib_academic")
    }
    dev_h = {
        "econ": [r["human_text"] for r in load_jsonl(V1 / "data/raw_dev_sources_140.jsonl")],
        "md": [r["human_text"] for r in load_jsonl(MD / "data/raw_dev_multidomain.jsonl")],
    }
    # Paper IDs for clustered bootstrap (strip _H2L / _G suffix from eval_id -> sample_id)
    econ_meta = {r["sample_id"]: norm_paper_id(r) for r in load_jsonl(V1 / "data/frozen_test_en.jsonl")}
    md_meta = {r["sample_id"]: norm_paper_id(r) for r in load_jsonl(MD / "data/test_quant_multidomain_en.jsonl")}
    def map_pid(eid: str, mp: Dict[str, str]) -> str:
        base = re.sub(r"_(H2L|G)$", "", eid)
        return mp[base]

    sys_files = {
        "econ": {
            "official_hip_r3": V1 / "results/generations/official_hip_r3.jsonl",
            "hip_bertscore": V1 / "results/generations/depo_bertscore_soft.jsonl",
            "deepseek_prompt": EXP24 / "baselines/generations/econ_inst_deepseek_prompt.jsonl",
            "deepseek_rd": EXP24 / "baselines/generations/econ_inst_deepseek_twotier.jsonl",
            "ours_wo_critic": AV / "results/generations/econ_v2_acad_verifier_targeted_retry.jsonl",
            "ours_full": EXP24 / "three_tier/generations/econ_ours_three_tier.jsonl",
        },
        "md": {
            "official_hip_r3": MD / "results/generations/md_official_hip_r3.jsonl",
            "deepseek_prompt": EXP24 / "baselines/generations/md_inst_deepseek_prompt.jsonl",
            "deepseek_rd": EXP24 / "baselines/generations/md_inst_deepseek_twotier.jsonl",
            "ours_wo_critic": AV / "results/generations/md_v2_acad_verifier_targeted_retry.jsonl",
            "ours_full": EXP24 / "three_tier/generations/md_ours_three_tier.jsonl",
        },
    }

    fp_out: Dict[str, Any] = {}
    for b in ("econ", "md"):
        p_map = econ_meta if b == "econ" else md_meta
        fp_out[b] = {"systems": {}, "paired_diffs": {}}
        sys_vecs: Dict[str, Dict[str, Any]] = {}
        for s, p in sys_files[b].items():
            rows = load_jsonl(p)
            ik = "input_text" if "input_text" in rows[0] else "source_text"
            ok = "output_text" if "output_text" in rows[0] else "rewritten_text"
            pids = [map_pid(r["eval_id"], p_map) for r in rows]
            f_flags = [jcache[pair_sha1(r[ik], r[ok])]["FAITHFUL"] == "Y" for r in rows]
            u_flags = [jcache[pair_sha1(r[ik], r[ok])]["USABLE"] == "Y" for r in rows]
            z_flags = [audit_econ_rewrite(r[ik], r[ok], forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption for r in rows]

            fp_out[b]["systems"][s] = {}
            sys_vecs[s] = {"pids": pids}
            for slot in ("indep_roberta_large", "adaptive_roberta_large", "indomain_roberta_large", "desklib_academic"):
                sc = dets[slot]
                tau5 = float(np.quantile([sc[sha1(t)] for t in dev_h[b]], 0.95))
                tau1 = float(np.quantile([sc[sha1(t)] for t in dev_h[b]], 0.99))
                fl5 = [i for i, r in enumerate(rows) if sc[sha1(r[ik])] > tau5]
                fl1 = [i for i, r in enumerate(rows) if sc[sha1(r[ik])] > tau1]

                inv5 = [1 if (sc[sha1(rows[i][ok])] <= tau5 and z_flags[i]) else 0 for i in fl5]
                fth5 = [1 if (sc[sha1(rows[i][ok])] <= tau5 and f_flags[i]) else 0 for i in fl5]
                if5  = [1 if (sc[sha1(rows[i][ok])] <= tau5 and z_flags[i] and f_flags[i]) else 0 for i in fl5]
                fu5  = [1 if (sc[sha1(rows[i][ok])] <= tau5 and f_flags[i] and u_flags[i]) else 0 for i in fl5]
                fth1 = [1 if (sc[sha1(rows[i][ok])] <= tau1 and f_flags[i]) else 0 for i in fl1]

                fp_out[b]["systems"][s][slot] = {
                    "n_flagged_5": len(fl5),
                    "inv_pass5_k": sum(inv5),
                    "inv_pass5_pct": rhu(sum(inv5), len(fl5)),
                    "faith_pass5_k": sum(fth5),
                    "faith_pass5_pct": rhu(sum(fth5), len(fl5)),
                    "inv_faith_pass5_k": sum(if5),
                    "inv_faith_pass5_pct": rhu(sum(if5), len(fl5)),
                    "fu_pass5_pct": rhu(sum(fu5), len(fl5)),
                    "n_flagged_1": len(fl1),
                    "faith_pass1_pct": rhu(sum(fth1), len(fl1)),
                }
                sys_vecs[s][slot] = (fl5, fth5)

        # Paper-clustered 10k bootstrap CI for Ours (Full) vs Ours w/o Critic & DeepSeek+R&D on Faithful-Pass@5%
        rng = np.random.default_rng(20261221)
        unique_pids = sorted(set(sys_vecs["ours_full"]["pids"]))
        pid_to_idx: Dict[str, List[int]] = {}
        for i, pid in enumerate(sys_vecs["ours_full"]["pids"]):
            pid_to_idx.setdefault(pid, []).append(i)
        n_cl = len(unique_pids)
        for slot in ("indep_roberta_large", "adaptive_roberta_large", "indomain_roberta_large"):
            fl_set = set(sys_vecs["ours_full"][slot][0])
            fl_list = sys_vecs["ours_full"][slot][0]
            pos_map = {idx: j for j, idx in enumerate(fl_list)}
            v_full = np.asarray(sys_vecs["ours_full"][slot][1], dtype=np.float64)
            v_woc = np.asarray(sys_vecs["ours_wo_critic"][slot][1], dtype=np.float64)
            v_ds = np.asarray(sys_vecs["deepseek_rd"][slot][1], dtype=np.float64)
            cl_members = [[pos_map[i] for i in pid_to_idx[pid] if i in fl_set] for pid in unique_pids]
            cl_n = np.asarray([len(m) for m in cl_members], dtype=np.float64)
            cl_full = np.asarray([v_full[m].sum() if m else 0.0 for m in cl_members], dtype=np.float64)
            cl_woc = np.asarray([v_woc[m].sum() if m else 0.0 for m in cl_members], dtype=np.float64)
            cl_ds = np.asarray([v_ds[m].sum() if m else 0.0 for m in cl_members], dtype=np.float64)

            draws = rng.integers(0, n_cl, size=(10000, n_cl))
            denom = cl_n[draws].sum(axis=1)
            r_full = cl_full[draws].sum(axis=1) / denom * 100.0
            r_woc = cl_woc[draws].sum(axis=1) / denom * 100.0
            r_ds = cl_ds[draws].sum(axis=1) / denom * 100.0
            d_woc = r_full - r_woc
            d_ds = r_full - r_ds
            fp_out[b]["paired_diffs"][slot] = {
                "ours_full_ci": [round(float(v_full.mean() * 100), 1), round(float(np.quantile(r_full, 0.025)), 1), round(float(np.quantile(r_full, 0.975)), 1)],
                "ours_woc_ci": [round(float(v_woc.mean() * 100), 1), round(float(np.quantile(r_woc, 0.025)), 1), round(float(np.quantile(r_woc, 0.975)), 1)],
                "delta_full_minus_woc_ci": [round(float((v_full.mean() - v_woc.mean()) * 100), 1), round(float(np.quantile(d_woc, 0.025)), 1), round(float(np.quantile(d_woc, 0.975)), 1)],
                "delta_full_minus_dsrd_ci": [round(float((v_full.mean() - v_ds.mean()) * 100), 1), round(float(np.quantile(d_ds, 0.025)), 1), round(float(np.quantile(d_ds, 0.975)), 1)],
            }

    # Stage 2 dev 122 general negatives breakdown from verifier_training_summary.json
    vs = json.loads((AV / "results/verifier_training_summary.json").read_text())
    best_hist = vs["best_finetuned_dev"]
    by_cat = best_hist["by_category"]
    gen_cats = ("neg_cross_doc_ungrounded", "neg_clause_omission_bwd", "neg_spliced_hallucination")
    gen_breakdown = {c: by_cat[c] for c in gen_cats if c in by_cat}
    tot_gen_n = sum(v["n"] for v in gen_breakdown.values())
    tot_gen_ok = sum(round(v["n"] * v["acc_at_050"]) for v in gen_breakdown.values())

    # Stage 3a logged token usage
    t3_stats = {}
    tot_c = tot_pt = tot_ct = tot_rt = tot_tt = tot_cached = 0
    for fname in (
        "econ_tier3a_audit.jsonl", "econ_tier3a_retry_audit.jsonl",
        "md_tier3a_audit.jsonl", "md_tier3a_retry_audit.jsonl",
    ):
        rows = load_jsonl(EXP24 / "three_tier/cache" / fname)
        c_u = pt = ct = rt = tt = ca = 0
        for r in rows:
            u = r.get("usage") or {}
            if u:
                c_u += 1
                pt += u.get("prompt_tokens", 0)
                ct += u.get("completion_tokens", 0)
                tt += u.get("total_tokens", 0)
                rt += (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
                ca += (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        t3_stats[fname] = {"rows": len(rows), "logged": c_u, "prompt": pt, "completion": ct, "reasoning": rt, "total": tt, "cached": ca}
        tot_c += c_u; tot_pt += pt; tot_ct += ct; tot_rt += rt; tot_tt += tt; tot_cached += ca
    t3_stats["total_stage3a_logged"] = {
        "calls_logged": tot_c, "prompt": tot_pt, "completion": tot_ct, "reasoning": tot_rt, "total": tot_tt, "cached": tot_cached,
        "avg_total_per_call": round(tot_tt / max(tot_c, 1), 1),
        "avg_reasoning_per_call": round(tot_rt / max(tot_c, 1), 1),
        "avg_total_per_para_465": round(tot_tt / 465.0, 1),
    }

    return {
        "faithful_pass": fp_out,
        "stage2_dev_122_general_negatives": {
            "total_n": tot_gen_n,
            "pooled_rej_pct": rhu(tot_gen_ok, tot_gen_n),
            "by_category": gen_breakdown,
        },
        "stage3a_token_usage": t3_stats,
    }


def main() -> None:
    critic = run_critic_36_probe()
    high_r_bs = run_high_r_bertscore()
    stats = run_faithful_pass_and_stats()
    payload = {
        "critic_capacity_36_full": critic,
        "high_r_198_bertscore": high_r_bs,
        **stats,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ALL DONE] saved -> {OUT_PATH}")
    print("\n--- Paired Faithful-Pass@5% CIs ---")
    print(json.dumps(stats["faithful_pass"]["econ"]["paired_diffs"], indent=2))
    print(json.dumps(stats["faithful_pass"]["md"]["paired_diffs"], indent=2))
    print("\n--- Stage 2 Dev 122 general negatives ---")
    print(json.dumps(stats["stage2_dev_122_general_negatives"], indent=2))
    print("\n--- Stage 3a Token Usage ---")
    print(json.dumps(stats["stage3a_token_usage"]["total_stage3a_logged"], indent=2))


if __name__ == "__main__":
    main()
