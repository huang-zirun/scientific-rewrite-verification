#!/usr/bin/env python3
"""Memory-safe dual-model Falcon-7B / Falcon-7B-Instruct detector engine.

Computes BOTH official zero-shot detectors in a single pair of model passes (loading ONLY
one 7B model into 48GB unified memory at a time, caching float16 shifted logits per chunk
on disk and deleting each logit array immediately after pass 2):

1. Binoculars (Hans et al., ICML 2024; ahans30/Binoculars):
   - Observer M1:  tiiuae/falcon-7b
   - Performer M2: tiiuae/falcon-7b-instruct
   - ppl = CE(performer_logits, target_ids)   [mean over tokens]
   - x_ppl = -sum_v softmax(observer_logits)_v * log_softmax(performer_logits)_v  [mean over tokens]
   - raw Binoculars score B(x) = ppl / x_ppl  (LOWER = more AI; official thresholds 0.8536 / 0.9015)
   - Cached AI-likeness score in det_binoculars.json: -B(x)  (HIGHER = more AI, consistent with panel)

2. Fast-DetectGPT Strong Config (Bao et al., ICLR 2024; baoguangsheng/fast-detect-gpt):
   - Sampling/Reference model M1: tiiuae/falcon-7b
   - Scoring model M2:            tiiuae/falcon-7b-instruct
   - Analytical conditional probability curvature:
       d(x) = (sum_t log p_M2(y_t) - sum_t E_{v~M1}[log p_M2(v)]) / sqrt(sum_t Var_{v~M1}[log p_M2(v)])
   - Cached AI-likeness score in det_fast_detectgpt_falcon.json: d(x)  (HIGHER = more AI)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from text_inventory import (  # noqa: E402
    DET_DIR,
    V1,
    collect_all_texts,
    load_jsonl,
    load_score_cache,
    save_score_cache,
    sha1_text,
)

OBSERVER_ID = "tiiuae/falcon-7b"
PERFORMER_ID = "tiiuae/falcon-7b-instruct"
BINOCULARS_SLOT = "binoculars"
FDG_FALCON_SLOT = "fast_detectgpt_falcon"


def resolve_device() -> str:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def compute_auroc(human_scores: Sequence[float], ai_scores: Sequence[float]) -> float:
    h = np.asarray(human_scores, dtype=np.float64)
    a = np.asarray(ai_scores, dtype=np.float64)
    diff = a[:, None] - h[None, :]
    return float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / (a.size * h.size))


def load_causal_lm(model_id: str, device: str) -> torch.nn.Module:
    dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
    print(f"[load] {model_id} dtype={dtype} device={device}", flush=True)
    t0 = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
    model.eval()
    model.to(device)
    print(f"[loaded] {model_id} in {time.time() - t0:.1f}s", flush=True)
    return model


def unload_model(model: Any, device: str) -> None:
    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def compute_pair_metrics(
    observer_logits_f32: torch.Tensor,
    performer_logits_f32: torch.Tensor,
    target_ids: torch.Tensor,
) -> Dict[str, float]:
    """Compute Binoculars & Fast-DetectGPT-Falcon analytically in float32 from shifted logits [T, V]."""
    # Alignment safeguard if vocab sizes ever differed
    v = min(observer_logits_f32.shape[-1], performer_logits_f32.shape[-1])
    obs = observer_logits_f32[:, :v]
    perf = performer_logits_f32[:, :v]

    # Fast-DetectGPT & Binoculars share probs_obs = softmax(obs) and lprobs_perf = log_softmax(perf)
    probs_obs = F.softmax(obs, dim=-1)
    lprobs_perf = F.log_softmax(perf, dim=-1)

    # Observed log-likelihood under performer M2 (falcon-7b-instruct)
    ll_perf = lprobs_perf.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)

    # E_{v ~ M1}[log p_M2(v)] and Var_{v ~ M1}[log p_M2(v)]
    mean_ref = (probs_obs * lprobs_perf).sum(dim=-1)
    second_moment = (probs_obs * lprobs_perf.square()).sum(dim=-1)
    var_ref = torch.clamp(second_moment - mean_ref.square(), min=0.0)

    # Fast-DetectGPT analytical conditional probability curvature (higher = more AI)
    denom = torch.sqrt(torch.clamp(var_ref.sum(), min=1e-10))
    fdg_curvature = float(((ll_perf.sum() - mean_ref.sum()) / denom).item())

    # Binoculars official formula (ahans30/Binoculars):
    #   ppl = CE(performer_logits, y) = -mean(ll_perf)
    #   x_ppl = entropy(observer_logits, performer_logits) = -mean(mean_ref)
    #   B = ppl / x_ppl  (lower = more AI; we cache -B so higher = more AI)
    ppl_perf = float((-ll_perf.mean()).item())
    x_ppl = float((-mean_ref.mean()).item())
    bino_raw = ppl_perf / max(x_ppl, 1e-10)

    # Diagnostic alternative (observer ppl / x_ppl) for sanity-check inspection only
    lprobs_obs = F.log_softmax(obs, dim=-1)
    ll_obs = lprobs_obs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    ppl_obs = float((-ll_obs.mean()).item())
    bino_obs_ppl_raw = ppl_obs / max(x_ppl, 1e-10)

    return {
        "binoculars_score_neg": -bino_raw,
        "binoculars_raw": bino_raw,
        "binoculars_obs_ppl_raw": bino_obs_ppl_raw,
        "fast_detectgpt_falcon": fdg_curvature,
        "ppl_perf": ppl_perf,
        "ppl_obs": ppl_obs,
        "x_ppl": x_ppl,
        "n_tokens": int(target_ids.numel()),
    }


def score_chunk(
    items: Sequence[Tuple[str, str]],
    tokenizer: Any,
    device: str,
    max_length: int,
    tmp_dir: Path,
) -> Dict[str, Dict[str, float]]:
    """Run observer pass -> disk float16 cache -> performer pass -> metrics -> cleanup."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tokenized: Dict[str, torch.Tensor] = {}
    for key, text in items:
        clean = (text or "").strip()
        if not clean:
            continue
        enc = tokenizer(
            clean,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        )
        ids = enc["input_ids"]
        if ids.shape[1] >= 2:
            tokenized[key] = ids

    # Pass 1: Observer M1 (tiiuae/falcon-7b)
    t1 = time.time()
    m1 = load_causal_lm(OBSERVER_ID, device)
    valid_keys = list(tokenized.keys())
    with torch.no_grad():
        for idx, key in enumerate(valid_keys, start=1):
            ids = tokenized[key].to(device)
            logits = m1(input_ids=ids, use_cache=False).logits[0, :-1, :]
            arr = logits.to(dtype=torch.float16).detach().cpu().numpy()
            np.save(tmp_dir / f"{key}.npy", arr)
            del ids, logits, arr
            if idx % 100 == 0 or idx == len(valid_keys):
                if device == "mps":
                    torch.mps.empty_cache()
                print(
                    f"  [pass1 observer] {idx}/{len(valid_keys)} elapsed={time.time() - t1:.1f}s",
                    flush=True,
                )
    unload_model(m1, device)

    # Pass 2: Performer M2 (tiiuae/falcon-7b-instruct)
    t2 = time.time()
    m2 = load_causal_lm(PERFORMER_ID, device)
    results: Dict[str, Dict[str, float]] = {}
    with torch.no_grad():
        for idx, key in enumerate(valid_keys, start=1):
            ids = tokenized[key].to(device)
            perf_logits = m2(input_ids=ids, use_cache=False).logits[0, :-1, :].float()
            target_ids = ids[0, 1:].long()
            npy_path = tmp_dir / f"{key}.npy"
            obs_logits = torch.from_numpy(np.load(npy_path)).to(device=device, dtype=torch.float32)
            metrics = compute_pair_metrics(obs_logits, perf_logits, target_ids)
            results[key] = metrics
            del ids, perf_logits, obs_logits, target_ids
            if npy_path.exists():
                npy_path.unlink()
            if idx % 100 == 0 or idx == len(valid_keys):
                if device == "mps":
                    torch.mps.empty_cache()
                print(
                    f"  [pass2 performer] {idx}/{len(valid_keys)} elapsed={time.time() - t2:.1f}s",
                    flush=True,
                )
    unload_model(m2, device)

    # Handle empty / 1-token edge cases
    for key, _ in items:
        if key not in results:
            results[key] = {
                "binoculars_score_neg": 0.0,
                "binoculars_raw": 1.0,
                "binoculars_obs_ppl_raw": 1.0,
                "fast_detectgpt_falcon": 0.0,
                "ppl_perf": 0.0,
                "ppl_obs": 0.0,
                "x_ppl": 1.0,
                "n_tokens": 0,
            }
    return results


def run_sanity(device: str, max_length: int) -> None:
    tok1 = AutoTokenizer.from_pretrained(OBSERVER_ID, local_files_only=True)
    tok2 = AutoTokenizer.from_pretrained(PERFORMER_ID, local_files_only=True)
    assert tok1.get_vocab() == tok2.get_vocab(), "Observer & Performer tokenizers differ!"
    print(f"[tokenizer] identical vocab size={len(tok1)}", flush=True)

    rows = load_jsonl(V1 / "data" / "raid_abstracts_paired_200.jsonl")
    items = [(sha1_text(r["text"]), r["text"]) for r in rows]
    # Deduplicate while preserving mapping
    uniq = list(dict(items).items())
    tmp_dir = DET_DIR / "results" / "_tmp_falcon_sanity"
    t0 = time.time()
    metrics_map = score_chunk(uniq, tok1, device=device, max_length=max_length, tmp_dir=tmp_dir)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    h_bino, a_bino = [], []
    h_bino_raw, a_bino_raw = [], []
    h_bino_obs, a_bino_obs = [], []
    h_fdg, a_fdg = [], []
    for r in rows:
        m = metrics_map[sha1_text(r["text"])]
        if r["label"] == "human":
            h_bino.append(m["binoculars_score_neg"])
            h_bino_raw.append(m["binoculars_raw"])
            h_bino_obs.append(-m["binoculars_obs_ppl_raw"])
            h_fdg.append(m["fast_detectgpt_falcon"])
        else:
            a_bino.append(m["binoculars_score_neg"])
            a_bino_raw.append(m["binoculars_raw"])
            a_bino_obs.append(-m["binoculars_obs_ppl_raw"])
            a_fdg.append(m["fast_detectgpt_falcon"])

    def summarize(h: List[float], a: List[float]) -> Dict[str, Any]:
        auroc = compute_auroc(h, a)
        t5 = float(np.quantile(h, 0.95))
        t1 = float(np.quantile(h, 0.99))
        return {
            "auroc": round(auroc, 4),
            "tpr_at_5pct_fpr": round(float(np.mean(np.asarray(a) > t5)), 4),
            "tpr_at_1pct_fpr": round(float(np.mean(np.asarray(a) > t1)), 4),
            "human_mean": round(float(np.mean(h)), 4),
            "human_std": round(float(np.std(h)), 4),
            "ai_mean": round(float(np.mean(a)), 4),
            "ai_std": round(float(np.std(a)), 4),
        }

    # Official Binoculars thresholds check (raw B(x) < 0.8536432310785527 for low-FPR, < 0.9015310749276843 for acc)
    raw_h = np.asarray(h_bino_raw)
    raw_a = np.asarray(a_bino_raw)
    summary = {
        "dataset": "raid_abstracts_paired_200.jsonl",
        "n_human": len(h_bino),
        "n_ai": len(a_bino),
        "max_length": max_length,
        "elapsed_sec": round(time.time() - t0, 1),
        "binoculars_official_performer_ppl": {
            **summarize(h_bino, a_bino),
            "raw_human_mean": round(float(np.mean(raw_h)), 4),
            "raw_ai_mean": round(float(np.mean(raw_a)), 4),
            "official_low_fpr_thr_0.8536_human_fpr": round(float(np.mean(raw_h < 0.8536432310785527)), 4),
            "official_low_fpr_thr_0.8536_ai_tpr": round(float(np.mean(raw_a < 0.8536432310785527)), 4),
            "official_acc_thr_0.9015_human_fpr": round(float(np.mean(raw_h < 0.9015310749276843)), 4),
            "official_acc_thr_0.9015_ai_tpr": round(float(np.mean(raw_a < 0.9015310749276843)), 4),
        },
        "binoculars_diagnostic_observer_ppl": summarize(h_bino_obs, a_bino_obs),
        "fast_detectgpt_falcon": summarize(h_fdg, a_fdg),
    }

    out_path = DET_DIR / "results" / "falcon_raid_sanity.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    # Also seed the main score caches with these 200 RAID scores right away!
    bino_cache = load_score_cache(
        BINOCULARS_SLOT,
        f"{OBSERVER_ID}+{PERFORMER_ID}",
        "zero-shot-binoculars-falcon7b (negated_ratio_higher_is_ai)",
    )
    fdg_cache = load_score_cache(
        FDG_FALCON_SLOT,
        f"{OBSERVER_ID}+{PERFORMER_ID}",
        "zero-shot-conditional-probability-curvature-falcon7b",
    )
    for k, m in metrics_map.items():
        bino_cache["scores"][k] = float(m["binoculars_score_neg"])
        fdg_cache["scores"][k] = float(m["fast_detectgpt_falcon"])
    save_score_cache(BINOCULARS_SLOT, bino_cache)
    save_score_cache(FDG_FALCON_SLOT, fdg_cache)
    print("[sanity] saved RAID scores into det_binoculars.json & det_fast_detectgpt_falcon.json", flush=True)


def run_score_all(device: str, max_length: int, chunk_size: int) -> None:
    tok = AutoTokenizer.from_pretrained(OBSERVER_ID, local_files_only=True)
    bino_cache = load_score_cache(
        BINOCULARS_SLOT,
        f"{OBSERVER_ID}+{PERFORMER_ID}",
        "zero-shot-binoculars-falcon7b (negated_ratio_higher_is_ai)",
    )
    fdg_cache = load_score_cache(
        FDG_FALCON_SLOT,
        f"{OBSERVER_ID}+{PERFORMER_ID}",
        "zero-shot-conditional-probability-curvature-falcon7b",
    )

    inventory = collect_all_texts(include_baselines=True)
    todo = [
        (k, t)
        for k, t in inventory.items()
        if (k not in bino_cache["scores"]) or (k not in fdg_cache["scores"])
    ]
    print(
        f"[score_all] inventory={len(inventory)} already_cached_bino={len(bino_cache['scores'])} "
        f"already_cached_fdg={len(fdg_cache['scores'])} todo={len(todo)} chunk_size={chunk_size}",
        flush=True,
    )
    if not todo:
        print("[score_all] nothing to score!", flush=True)
        return

    tmp_dir = DET_DIR / "results" / "_tmp_falcon_chunk"
    t0 = time.time()
    n_chunks = math.ceil(len(todo) / chunk_size)
    for ci in range(n_chunks):
        chunk = todo[ci * chunk_size : (ci + 1) * chunk_size]
        print(
            f"[chunk {ci + 1}/{n_chunks}] size={len(chunk)} total_elapsed={time.time() - t0:.1f}s",
            flush=True,
        )
        shutil.rmtree(tmp_dir, ignore_errors=True)
        metrics_map = score_chunk(chunk, tok, device=device, max_length=max_length, tmp_dir=tmp_dir)
        for k, m in metrics_map.items():
            bino_cache["scores"][k] = float(m["binoculars_score_neg"])
            fdg_cache["scores"][k] = float(m["fast_detectgpt_falcon"])
        save_score_cache(BINOCULARS_SLOT, bino_cache)
        save_score_cache(FDG_FALCON_SLOT, fdg_cache)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(
            f"[chunk {ci + 1}/{n_chunks} saved] bino={len(bino_cache['scores'])} "
            f"fdg={len(fdg_cache['scores'])} total_elapsed={time.time() - t0:.1f}s",
            flush=True,
        )
    print(f"[ALL DONE] total_elapsed={time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("sanity", "score_all"), required=True)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--chunk_size", type=int, default=512)
    args = parser.parse_args()

    device = resolve_device()
    print(f"[falcon_detectors] mode={args.mode} device={device} max_length={args.max_length}", flush=True)
    if args.mode == "sanity":
        run_sanity(device=device, max_length=args.max_length)
    else:
        run_score_all(device=device, max_length=args.max_length, chunk_size=args.chunk_size)


if __name__ == "__main__":
    main()
