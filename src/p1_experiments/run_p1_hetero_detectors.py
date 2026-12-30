#!/usr/bin/env python3
"""P1-2: Heterogeneous Architecture + Multi-Seed Detector Suite & Unified Scoring.

Trains non-RoBERTa heterogeneous detectors on the EXACT same strictly disjoint splits:
  1. `indep_deberta_v3_large` (microsoft/deberta-v3-large, 1,440 disjoint LongCat-2.5 pairs)
  2. `indep_modernbert_large` (answerdotai/ModernBERT-large, 1,440 disjoint LongCat-2.5 pairs)
  3. `adaptive_deberta_v3_large` (microsoft/deberta-v3-large, 3,521+720 Retrained split)
  4. `adaptive_modernbert_large` (answerdotai/ModernBERT-large, 3,521+720 Retrained split)
  5. Multi-seed `indep_roberta_large` (seeds 42 [existing], 101, 202) &
     multi-seed `adaptive_roberta_large` (seeds 42 [existing], 101, 202)

And evaluates ALL detectors (M4 RoBERTa x3 seeds + DeBERTa-v3-Large + ModernBERT-Large) on
every headline system (including new P1-1 Qwen3-4B-Instruct LoRA variants!) + 390 two-sided
human drafts + RAID-200 + 159 dev sanity set.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
V1 = ROOT / "supporting" / "econ_hip_v1"
MD = ROOT / "supporting" / "multidomain_v2"
AV = ROOT / "supporting" / "deberta_verifier"
EXP24 = ROOT / "data" / "results"
DET_DIR = EXP24 / "detectors"
P1_DET = EXP24 / "p1_experiments" / "detectors"
P1_INST = EXP24 / "p1_experiments" / "instruct_lora"

sys.path.insert(0, str(ROOT / "src" / "verifiers"))
from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def rhu(k: int, n: int) -> float:
    return float((Decimal(k * 100) / Decimal(max(n, 1))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def auroc(h: np.ndarray, a: np.ndarray) -> float:
    diff = a[:, None] - h[None, :]
    return float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / (a.size * h.size))


def clear_mps() -> None:
    gc.collect()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run_train_job(kind: str, model_id: str, slot_name: str, seed: int, epochs: int, lr: float, grad_ckpt: bool) -> Path:
    ckpt_dir = P1_DET / "checkpoints" / slot_name
    sum_p = P1_DET / "main" / f"{slot_name}_training.json"
    if (ckpt_dir / "config.json").exists() and sum_p.exists():
        print(f"[P1-2 Skip] {slot_name} already trained -> {ckpt_dir}", flush=True)
        return ckpt_dir
    script = DET_DIR / "src" / ("train_indep_detector.py" if kind == "indep" else "train_adaptive_detector.py")
    cmd = [
        sys.executable, str(script),
        "--model_id", model_id,
        "--epochs", str(epochs),
        "--batch_size", "4",
        "--grad_accum", "4",
        "--lr", str(lr),
        "--seed", str(seed),
        "--skip_inventory_score",
        "--out_dir", str(ckpt_dir),
        "--summary_path", str(sum_p),
    ]
    if grad_ckpt:
        cmd.append("--grad_ckpt")
    t0 = time.time()
    print(f"[P1-2 Train START] {slot_name} ({model_id}, kind={kind}, seed={seed}, ep={epochs}, lr={lr})", flush=True)
    r = subprocess.run(cmd)
    print(f"[P1-2 Train END] {slot_name} rc={r.returncode} elapsed={time.time()-t0:.1f}s", flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"Training failed for {slot_name} (rc={r.returncode})")
    return ckpt_dir


def collect_p1_eval_inventory() -> Tuple[Dict[str, str], Dict[str, Dict[str, Path]], Dict[str, Dict[str, Path]]]:
    """Collect focused inventory (~4,500 texts) covering RAID, dev, calib, all main systems,
    all P1-1 Instruct-LoRA systems, and all two-sided human controls."""
    texts: Dict[str, str] = {}

    def add(t: Any) -> None:
        if isinstance(t, str) and t:
            texts.setdefault(sha1(t), t)

    for r in load_jsonl(V1 / "data/raid_abstracts_paired_200.jsonl"):
        add(r.get("text"))
    for r in load_jsonl(V1 / "data/raw_dev_sources_140.jsonl"):
        add(r.get("human_text"))
    for r in load_jsonl(MD / "data/raw_dev_multidomain.jsonl"):
        add(r.get("human_text"))
    for r in load_jsonl(MD / "data/dev_quant_multidomain_en.jsonl"):
        add(r.get("target_text"))
        add(r.get("source_text"))
    for r in load_jsonl(V1 / "data/frozen_test_en.jsonl"):
        add(r.get("human_text"))
        add(r.get("ai_h2l_text"))
        add(r.get("ai_gen_text"))
    for r in load_jsonl(MD / "data/test_quant_multidomain_en.jsonl"):
        add(r.get("human_text"))
        add(r.get("ai_h2l_text"))
        add(r.get("ai_gen_text"))

    sys_map: Dict[str, Dict[str, Path]] = {
        "econ": {
            "official_hip_r3": V1 / "results/generations/official_hip_r3.jsonl",
            "hip_bertscore": V1 / "results/generations/depo_bertscore_soft.jsonl",
            "deepseek_prompt": EXP24 / "baselines/generations/econ_inst_deepseek_prompt.jsonl",
            "deepseek_rd": EXP24 / "baselines/generations/econ_inst_deepseek_twotier.jsonl",
            "base_lora_only": MD / "results/generations/econ_v2_multidomain_sft_only.jsonl",
            "ours_wo_critic": AV / "results/generations/econ_v2_acad_verifier_targeted_retry.jsonl",
            "ours_full": EXP24 / "three_tier/generations/econ_ours_three_tier.jsonl",
            "instruct_lora_only": P1_INST / "generations/econ_instruct_lora_only.jsonl",
            "instruct_wo_critic": P1_INST / "generations/econ_instruct_wo_critic.jsonl",
            "instruct_full": P1_INST / "generations/econ_instruct_full.jsonl",
        },
        "md": {
            "official_hip_r3": MD / "results/generations/md_official_hip_r3.jsonl",
            "deepseek_prompt": EXP24 / "baselines/generations/md_inst_deepseek_prompt.jsonl",
            "deepseek_rd": EXP24 / "baselines/generations/md_inst_deepseek_twotier.jsonl",
            "base_lora_only": MD / "results/generations/md_v2_multidomain_sft_only.jsonl",
            "ours_wo_critic": AV / "results/generations/md_v2_acad_verifier_targeted_retry.jsonl",
            "ours_full": EXP24 / "three_tier/generations/md_ours_three_tier.jsonl",
            "instruct_lora_only": P1_INST / "generations/md_instruct_lora_only.jsonl",
            "instruct_wo_critic": P1_INST / "generations/md_instruct_wo_critic.jsonl",
            "instruct_full": P1_INST / "generations/md_instruct_full.jsonl",
        },
    }
    ts_map: Dict[str, Dict[str, Path]] = {
        "econ": {
            "deepseek": EXP24 / "baselines/generations/twosided_human_econ_deepseek.jsonl",
            "longcat": EXP24 / "baselines/generations/twosided_human_econ_longcat.jsonl",
            "ours_wo_critic": DET_DIR / "results/twosided_human_econ_ours_frozen.jsonl",
            "ours_full": EXP24 / "three_tier/generations/twosided_human_econ_ours_three_tier.jsonl",
            "instruct_wo_critic": P1_INST / "generations/twosided_human_econ_instruct_wo_critic.jsonl",
        },
        "md": {
            "deepseek": EXP24 / "baselines/generations/twosided_human_md_deepseek.jsonl",
            "longcat": EXP24 / "baselines/generations/twosided_human_md_longcat.jsonl",
            "ours_wo_critic": DET_DIR / "results/twosided_human_md_ours_frozen.jsonl",
            "ours_full": EXP24 / "three_tier/generations/twosided_human_md_ours_three_tier.jsonl",
            "instruct_wo_critic": P1_INST / "generations/twosided_human_md_instruct_wo_critic.jsonl",
        },
    }

    for mp in (sys_map, ts_map):
        for b_dict in mp.values():
            for p in b_dict.values():
                if p.exists():
                    for r in load_jsonl(p):
                        add(r.get("input_text"))
                        add(r.get("output_text"))
    return texts, sys_map, ts_map


@torch.no_grad()
def score_checkpoint(slot: str, ckpt_dir: Path, inventory: Dict[str, str], device: str) -> Dict[str, float]:
    cache_dir = P1_DET / "score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_dir / f"det_{slot}.json"
    scores: Dict[str, float] = json.loads(cp.read_text(encoding="utf-8"))["scores"] if cp.exists() else {}
    todo = [(k, t) for k, t in inventory.items() if k not in scores]
    if not todo:
        print(f"[P1-2 Score] {slot}: 100% cached ({len(scores)})", flush=True)
        return scores

    todo.sort(key=lambda kv: (len(kv[1]), kv[0]))
    t0 = time.time()
    print(f"[P1-2 Score] {slot}: scoring {len(todo)} texts from {ckpt_dir}", flush=True)
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True)
    mod = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir), dtype=torch.float32, local_files_only=True).to(device).eval()

    bs = 12 if "deberta" in slot else 16
    for st in range(0, len(todo), 1000):
        chunk = todo[st : st + 1000]
        for b0 in range(0, len(chunk), bs):
            sub = chunk[b0 : b0 + bs]
            enc = tok([t for _, t in sub], truncation=True, max_length=512, padding=True, return_tensors="pt").to(device)
            if device == "mps":
                with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                    logits = mod(**enc).logits
            else:
                logits = mod(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
            for (k, _), pr in zip(sub, probs):
                scores[k] = float(pr)
        tmp = cp.with_suffix(".tmp")
        tmp.write_text(json.dumps({"slot": slot, "ckpt": str(ckpt_dir), "scores": scores}), encoding="utf-8")
        tmp.replace(cp)
        clear_mps()
        print(f"  [{slot}] {min(st+1000, len(todo))}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)
    del mod, tok
    clear_mps()
    return scores


def evaluate_all_p1_detectors() -> None:
    device = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
    inventory, sys_map, ts_map = collect_p1_eval_inventory()
    print(f"[P1-2 Eval] focused inventory={len(inventory)} texts", flush=True)

    # All candidate checkpoints (existing seed 42 M4 + all new P1-2 checkpoints that exist)
    candidates: List[Tuple[str, Path]] = [
        ("indep_roberta_s42", DET_DIR / "checkpoints/indep_roberta_large_best"),
        ("indep_roberta_s101", P1_DET / "checkpoints/indep_roberta_large_s101"),
        ("indep_roberta_s202", P1_DET / "checkpoints/indep_roberta_large_s202"),
        ("indep_deberta_v3_large", P1_DET / "checkpoints/indep_deberta_v3_large"),
        ("indep_modernbert_large", P1_DET / "checkpoints/indep_modernbert_large"),
        ("adaptive_roberta_s42", DET_DIR / "checkpoints/adaptive_roberta_large_best"),
        ("adaptive_roberta_s101", P1_DET / "checkpoints/adaptive_roberta_large_s101"),
        ("adaptive_roberta_s202", P1_DET / "checkpoints/adaptive_roberta_large_s202"),
        ("adaptive_deberta_v3_large", P1_DET / "checkpoints/adaptive_deberta_v3_large"),
        ("adaptive_modernbert_large", P1_DET / "checkpoints/adaptive_modernbert_large"),
        ("indomain_roberta_s42", DET_DIR / "checkpoints/indomain_roberta_large_best"),
    ]
    all_scores: Dict[str, Dict[str, float]] = {}
    for slot, cdir in candidates:
        if (cdir / "config.json").exists():
            all_scores[slot] = score_checkpoint(slot, cdir, inventory, device)

    # Load judge cache for F@5
    sys.path.insert(0, str(EXP24 / "baselines" / "src"))
    from run_full465_gemini_judge import seed_existing_annotation_cache  # noqa: E402
    jcache = seed_existing_annotation_cache()
    for p in (
        EXP24 / "baselines/results/blind_judge/full465_gemini_4_neon_medium_cache.jsonl",
        P1_INST / "judge_cache_instruct_lora.jsonl",
    ):
        if p.exists():
            for r in load_jsonl(p):
                if r.get("api_ok") and r.get("pair_sha1"):
                    jcache[r["pair_sha1"]] = r

    def pair_sha1(s: str, r: str) -> str:
        return hashlib.sha1((s.strip() + "\n<SEP>\n" + r.strip()).encode("utf-8")).hexdigest()

    dev_h = {
        "econ": [r["human_text"] for r in load_jsonl(V1 / "data/raw_dev_sources_140.jsonl")],
        "md": [r["human_text"] for r in load_jsonl(MD / "data/raw_dev_multidomain.jsonl")],
    }
    test_h = {
        "econ": [r["human_text"] for r in load_jsonl(V1 / "data/frozen_test_en.jsonl")],
        "md": [r["human_text"] for r in load_jsonl(MD / "data/test_quant_multidomain_en.jsonl")],
    }
    raid = load_jsonl(V1 / "data/raid_abstracts_paired_200.jsonl")
    dev159 = load_jsonl(MD / "data/dev_quant_multidomain_en.jsonl")

    zfc_memo: Dict[Tuple[str, str], bool] = {}

    def zfc(s: str, o: str) -> bool:
        k = (sha1(s), sha1(o))
        if k not in zfc_memo:
            zfc_memo[k] = bool(audit_econ_rewrite(s, o, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption)
        return zfc_memo[k]

    report: Dict[str, Any] = {"detectors": {}}
    for slot, sc in all_scores.items():
        rh = np.asarray([sc[sha1(r["text"])] for r in raid if r["label"] == "human"])
        ra = np.asarray([sc[sha1(r["text"])] for r in raid if r["label"] != "human"])
        dh159 = np.asarray([sc[sha1(r["target_text"])] for r in dev159])
        da159 = np.asarray([sc[sha1(r["source_text"])] for r in dev159])

        d_out: Dict[str, Any] = {
            "raid_auroc": round(auroc(rh, ra), 3),
            "dev159_auroc": round(auroc(dh159, da159), 3),
            "benchmarks": {},
            "twosided": {},
        }
        for b in ("econ", "md"):
            dh = np.asarray([sc[sha1(t)] for t in dev_h[b]])
            th = np.asarray([sc[sha1(t)] for t in test_h[b]])
            tau5, tau1 = float(np.quantile(dh, 0.95)), float(np.quantile(dh, 0.99))
            b_out: Dict[str, Any] = {
                "human_emp_fpr5": rhu(int((th > tau5).sum()), len(th)),
                "human_emp_fpr1": rhu(int((th > tau1).sum()), len(th)),
                "systems": {},
            }
            for sname, sp in sys_map[b].items():
                if not sp.exists():
                    continue
                rows = load_jsonl(sp)
                orig_s = np.asarray([sc[sha1(r["input_text"])] for r in rows])
                out_s = np.asarray([sc[sha1(r["output_text"])] for r in rows])
                z_arr = np.asarray([zfc(r["input_text"], r["output_text"]) for r in rows], dtype=bool)
                fl5 = orig_s > tau5
                fl1 = orig_s > tau1
                p5 = int(((out_s[fl5] <= tau5) & z_arr[fl5]).sum())
                p1 = int(((out_s[fl1] <= tau1) & z_arr[fl1]).sum())
                # F@5 if judge cached for all rows
                j_ok = [jcache.get(pair_sha1(r["input_text"], r["output_text"])) for r in rows]
                f5_val = None
                if all(x is not None for x in j_ok):
                    jf = np.asarray([x["FAITHFUL"] == "Y" for x in j_ok], dtype=bool)
                    f5_val = rhu(int(((out_s[fl5] <= tau5) & jf[fl5]).sum()), int(fl5.sum()))
                # G subset
                g_mask = np.asarray([r.get("subset") == "G" for r in rows], dtype=bool)
                fl5_g = fl5 & g_mask
                p5_g = rhu(int(((out_s[fl5_g] <= tau5) & z_arr[fl5_g]).sum()), int(fl5_g.sum())) if fl5_g.sum() else None
                b_out["systems"][sname] = {
                    "rule_pass": rhu(int(z_arr.sum()), len(z_arr)),
                    "auroc": round(auroc(th, out_s), 3),
                    "n_flag5": int(fl5.sum()),
                    "pass5": rhu(p5, int(fl5.sum())),
                    "f5": f5_val,
                    "n_flag1": int(fl1.sum()),
                    "pass1": rhu(p1, int(fl1.sum())),
                    "g_pass5": p5_g,
                }
            # Raw AI baseline from ours_full inputs
            ref_rows = load_jsonl(sys_map[b]["ours_full"])
            raw_s = np.asarray([sc[sha1(r["input_text"])] for r in ref_rows])
            b_out["raw_ai_auroc"] = round(auroc(th, raw_s), 3)
            b_out["raw_ai_tpr5"] = rhu(int((raw_s > tau5).sum()), len(raw_s))
            d_out["benchmarks"][b] = b_out

            # Two-sided human
            ts_out: Dict[str, Any] = {}
            for sname, sp in ts_map[b].items():
                if not sp.exists():
                    continue
                rows = load_jsonl(sp)
                os_h = np.asarray([sc[sha1(r["output_text"])] for r in rows])
                ts_out[sname] = {
                    "fpr5": rhu(int((os_h > tau5).sum()), len(os_h)),
                    "fpr1": rhu(int((os_h > tau1).sum()), len(os_h)),
                }
            d_out["twosided"][b] = ts_out
        report["detectors"][slot] = d_out

    out_p = P1_DET / "main" / "p1_detector_suite_summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[P1-2 Eval DONE] wrote {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("train_hetero", "train_adaptive_seeds", "eval_only"), required=True)
    args = ap.parse_args()

    if args.mode == "train_hetero":
        # 1. Independent heterogeneous detectors (1,440 disjoint LongCat-2.5 pairs)
        run_train_job("indep", "microsoft/deberta-v3-large", "indep_deberta_v3_large", seed=42, epochs=3, lr=1.5e-5, grad_ckpt=True)
        run_train_job("indep", "answerdotai/ModernBERT-large", "indep_modernbert_large", seed=42, epochs=3, lr=3.0e-5, grad_ckpt=False)
        # 2. Retrained heterogeneous detector (DeBERTa-v3-Large, 3,521+720 pairs)
        run_train_job("adaptive", "microsoft/deberta-v3-large", "adaptive_deberta_v3_large", seed=42, epochs=3, lr=1.5e-5, grad_ckpt=True)
        run_train_job("adaptive", "answerdotai/ModernBERT-large", "adaptive_modernbert_large", seed=42, epochs=3, lr=3.0e-5, grad_ckpt=False)
        evaluate_all_p1_detectors()
    elif args.mode == "train_adaptive_seeds":
        run_train_job("adaptive", "FacebookAI/roberta-large", "adaptive_roberta_large_s101", seed=101, epochs=3, lr=1.5e-5, grad_ckpt=True)
        run_train_job("adaptive", "FacebookAI/roberta-large", "adaptive_roberta_large_s202", seed=202, epochs=3, lr=1.5e-5, grad_ckpt=True)
        evaluate_all_p1_detectors()
    else:
        evaluate_all_p1_detectors()


if __name__ == "__main__":
    main()
