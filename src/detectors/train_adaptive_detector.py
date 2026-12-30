#!/usr/bin/env python3
"""Train & score the Adaptive In-Domain RoBERTa-large Detector (Experiment A).

Training data (strictly paper-isolated from dev and both test sets):
- 3,521 human paragraphs (label 0) from train_quant_multidomain_en.jsonl
- 3,521 raw AI drafts (label 1) from train_quant_multidomain_en.jsonl
- 720 frozen-pipeline rewritten AI outputs (label 1) from adaptive_data/train_rewrites.jsonl

Dev data (model selection only, paper-disjoint from train and both test sets):
- 159 human paragraphs (label 0) from dev_quant_multidomain_en.jsonl
- 159 raw AI drafts (label 1) from dev_quant_multidomain_en.jsonl
- 159 frozen-pipeline rewritten AI outputs (label 1) from adaptive_data/dev_rewrites.jsonl

Checkpoint selection criterion: mean(dev_auroc_raw, dev_auroc_rewritten), tie-broken by
dev_auroc_combined and negative dev loss, so the adaptive detector excels at catching BOTH
raw AI AND rewritten AI without sacrificing human precision.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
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
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from text_inventory import (  # noqa: E402
    DET_DIR,
    MD,
    V1,
    collect_all_texts,
    load_jsonl,
    load_score_cache,
    save_score_cache,
)

ADAPT_DIR = DET_DIR / "results" / "adaptive_data"
SLOT = "adaptive_roberta_large"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_paper_ids(rows: Sequence[Dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for r in rows:
        for k in ("doc_id", "arxiv_id", "paper_id"):
            v = r.get(k)
            if v:
                out.add(str(v).replace("arxiv:", "").strip())
    return out


def compute_auroc(human: Sequence[float], ai: Sequence[float]) -> float:
    h = np.asarray(human, dtype=np.float64)
    a = np.asarray(ai, dtype=np.float64)
    diff = a[:, None] - h[None, :]
    return float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / (a.size * h.size))


@torch.no_grad()
def score_texts_model(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    device: str,
    batch_size: int = 16,
    max_length: int = 512,
) -> List[float]:
    model.eval()
    probs: List[float] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        if device == "mps":
            with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                logits = model(**enc).logits
        else:
            logits = model(**enc).logits
        p_ai = F.softmax(logits.float(), dim=-1)[:, 1].detach().cpu().tolist()
        probs.extend(float(v) for v in p_ai)
    return probs


def eval_dev(
    model: torch.nn.Module,
    tokenizer: Any,
    dev_h: Sequence[str],
    dev_raw: Sequence[str],
    dev_rew: Sequence[str],
    device: str,
    max_length: int = 512,
) -> Dict[str, Any]:
    sh = np.asarray(score_texts_model(model, tokenizer, dev_h, device, max_length=max_length))
    sr = np.asarray(score_texts_model(model, tokenizer, dev_raw, device, max_length=max_length))
    sw = np.asarray(score_texts_model(model, tokenizer, dev_rew, device, max_length=max_length))
    sa = np.concatenate([sr, sw])

    tau5 = float(np.quantile(sh, 0.95))
    tau1 = float(np.quantile(sh, 0.99))
    au_raw = compute_auroc(sh, sr)
    au_rew = compute_auroc(sh, sw)
    au_all = compute_auroc(sh, sa)
    return {
        "auroc_raw": round(au_raw, 6),
        "auroc_rewritten": round(au_rew, 6),
        "auroc_mean": round(0.5 * (au_raw + au_rew), 6),
        "auroc_combined": round(au_all, 6),
        "tpr5_raw": round(float(np.mean(sr > tau5)), 4),
        "tpr1_raw": round(float(np.mean(sr > tau1)), 4),
        "tpr5_rewritten": round(float(np.mean(sw > tau5)), 4),
        "tpr1_rewritten": round(float(np.mean(sw > tau1)), 4),
        "human_mean": round(float(sh.mean()), 4),
        "raw_mean": round(float(sr.mean()), 4),
        "rewritten_mean": round(float(sw.mean()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="FacebookAI/roberta-large")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rew_repeat", type=int, default=1, help="Copies of rewritten train AI rows (1=natural)")
    parser.add_argument("--out_dir", default=str(DET_DIR / "checkpoints" / "adaptive_roberta_large_best"))
    parser.add_argument("--summary_path", default=str(DET_DIR / "results" / "adaptive_roberta_training.json"))
    parser.add_argument("--skip_inventory_score", action="store_true")
    parser.add_argument("--grad_ckpt", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
    t0 = time.time()

    train_rows = load_jsonl(MD / "data" / "train_quant_multidomain_en.jsonl")
    dev_rows = load_jsonl(MD / "data" / "dev_quant_multidomain_en.jsonl")
    tr_rew_rows = load_jsonl(ADAPT_DIR / "train_rewrites.jsonl")
    dv_rew_rows = load_jsonl(ADAPT_DIR / "dev_rewrites.jsonl")
    econ_test = load_jsonl(V1 / "data" / "frozen_test_en.jsonl")
    md_test = load_jsonl(MD / "data" / "test_quant_multidomain_en.jsonl")

    tr_ids = extract_paper_ids(train_rows) | extract_paper_ids(tr_rew_rows)
    dv_ids = extract_paper_ids(dev_rows) | extract_paper_ids(dv_rew_rows)
    test_ids = extract_paper_ids(econ_test) | extract_paper_ids(md_test)
    assert len(tr_ids & test_ids) == 0, "Leakage: adaptive train & test overlap!"
    assert len(dv_ids & test_ids) == 0, "Leakage: adaptive dev & test overlap!"
    assert len(tr_ids & dv_ids) == 0, "Leakage: adaptive train & dev overlap!"
    del econ_test, md_test

    train_ex: List[Tuple[str, int]] = []
    for r in train_rows:
        train_ex.append((r["target_text"], 0))
        train_ex.append((r["source_text"], 1))
    for _ in range(args.rew_repeat):
        for r in tr_rew_rows:
            train_ex.append((r["output_text"], 1))

    dev_h = [r["target_text"] for r in dev_rows]
    dev_raw = [r["source_text"] for r in dev_rows]
    dev_rew = [r["output_text"] for r in dv_rew_rows]

    print(
        f"[adaptive init] train_ex={len(train_ex)} (human={len(train_rows)}, "
        f"raw_ai={len(train_rows)}, rew_ai={len(tr_rew_rows)*args.rew_repeat}) "
        f"dev=(h={len(dev_h)}, raw={len(dev_raw)}, rew={len(dev_rew)}) device={device}",
        flush=True,
    )

    local_only = os.environ.get("HF_HUB_OFFLINE", "1") == "1"
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, local_files_only=local_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_id,
        num_labels=2,
        id2label={0: "human", 1: "ai"},
        label2id={"human": 0, "ai": 1},
        dtype=torch.float32,
        local_files_only=local_only,
    ).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    param_groups = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)

    steps_per_epoch = math.ceil(len(train_ex) / args.batch_size)
    opt_steps_per_epoch = math.ceil(steps_per_epoch / args.grad_accum)
    total_opt_steps = opt_steps_per_epoch * args.epochs
    warmup_steps = int(0.1 * total_opt_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    eval_every_micro = max(steps_per_epoch // 2, 1)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    history: List[Dict[str, Any]] = []
    best_key = (-1.0, -1.0, -1.0)
    best_meta: Dict[str, Any] = {}
    global_opt_step = 0

    for epoch in range(1, args.epochs + 1):
        rng = random.Random(args.seed + epoch * 1000)
        order = list(range(len(train_ex)))
        rng.shuffle(order)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_n = 0
        ep_t0 = time.time()

        for step_idx, start in enumerate(range(0, len(order), args.batch_size), start=1):
            batch_idx = order[start : start + args.batch_size]
            texts = [train_ex[i][0] for i in batch_idx]
            y = torch.tensor([train_ex[i][1] for i in batch_idx], dtype=torch.long, device=device)
            enc = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            if device == "mps":
                with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                    logits = model(**enc).logits
                    loss = F.cross_entropy(logits.float(), y, label_smoothing=0.02)
            else:
                logits = model(**enc).logits
                loss = F.cross_entropy(logits.float(), y, label_smoothing=0.02)
            (loss / args.grad_accum).backward()
            running_loss += float(loss.item()) * len(batch_idx)
            running_n += len(batch_idx)

            is_last_micro = step_idx == steps_per_epoch
            if step_idx % args.grad_accum == 0 or is_last_micro:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

            if step_idx % 50 == 0 or is_last_micro:
                if device == "mps":
                    torch.mps.empty_cache()
                if step_idx % 100 == 0 or is_last_micro:
                    print(
                        f"[adaptive ep {epoch}/{args.epochs} step {step_idx}/{steps_per_epoch}] "
                        f"loss={running_loss / max(running_n, 1):.4f} elapsed={time.time() - ep_t0:.1f}s",
                        flush=True,
                    )

            if step_idx == eval_every_micro or is_last_micro:
                dev_m = eval_dev(model, tokenizer, dev_h, dev_raw, dev_rew, device, max_length=args.max_length)
                tag = f"ep{epoch}_half" if not is_last_micro else f"ep{epoch}_end"
                rec = {
                    "checkpoint_tag": tag,
                    "epoch": round(epoch - 1 + step_idx / steps_per_epoch, 3),
                    "global_opt_step": global_opt_step,
                    "train_loss": round(running_loss / max(running_n, 1), 6),
                    "dev": dev_m,
                    "elapsed_sec": round(time.time() - t0, 1),
                }
                history.append(rec)
                print(
                    f"[adaptive eval {tag}] au_raw={dev_m['auroc_raw']:.4f} au_rew={dev_m['auroc_rewritten']:.4f} "
                    f"au_mean={dev_m['auroc_mean']:.4f} tpr5_rew={dev_m['tpr5_rewritten']:.4f}",
                    flush=True,
                )
                key = (dev_m["auroc_mean"], dev_m["auroc_combined"], dev_m["tpr5_rewritten"])
                if key > best_key:
                    best_key = key
                    best_meta = rec
                    model.save_pretrained(out_dir)
                    tokenizer.save_pretrained(out_dir)
                    print(f"[adaptive saved best] -> {out_dir} ({tag})", flush=True)
                model.train()
                if device == "mps":
                    torch.mps.empty_cache()

    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

    n_scored = 0
    if not args.skip_inventory_score:
        best_model = AutoModelForSequenceClassification.from_pretrained(out_dir, local_files_only=True).to(device)
        inventory = collect_all_texts(include_baselines=True)
        cache = load_score_cache(
            SLOT,
            str(out_dir),
            "roberta-large-adaptive-supervised-3521pairs+720rewrites",
        )
        cache["scores"] = {}  # fresh scores for newly trained checkpoint
        keys = list(inventory.keys())
        texts = [inventory[k] for k in keys]
        ts0 = time.time()
        for start in range(0, len(keys), 400):
            sub_k = keys[start : start + 400]
            sub_t = texts[start : start + 400]
            sc = score_texts_model(best_model, tokenizer, sub_t, device, batch_size=12, max_length=args.max_length)
            for k, v in zip(sub_k, sc):
                cache["scores"][k] = float(v)
            save_score_cache(SLOT, cache)
            if device == "mps":
                torch.mps.empty_cache()
            print(f"[adaptive score] {min(start + 400, len(keys))}/{len(keys)} elapsed={time.time() - ts0:.1f}s", flush=True)
        n_scored = len(cache["scores"])

    summary = {
        "slot": SLOT,
        "model_id": args.model_id,
        "checkpoint_dir": str(out_dir),
        "seed": args.seed,
        "epochs": args.epochs,
        "train_human": len(train_rows),
        "train_raw_ai": len(train_rows),
        "train_rewritten_ai": len(tr_rew_rows) * args.rew_repeat,
        "dev_human": len(dev_h),
        "dev_raw_ai": len(dev_raw),
        "dev_rewritten_ai": len(dev_rew),
        "best_checkpoint": best_meta,
        "history": history,
        "n_scored": n_scored,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    sum_p = Path(args.summary_path)
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[adaptive ALL DONE] summary -> {sum_p}", flush=True)


if __name__ == "__main__":
    main()
