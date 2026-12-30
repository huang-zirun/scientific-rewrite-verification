#!/usr/bin/env python3
"""Train & score the Independent-Data In-Domain RoBERTa-large Detector (Experiment B).

Trained strictly on papers and generator family (LongCat-2.5) independent of the
v2 rewriter's training corpus and both test sets:
- Train: baselines/indep_detector_data/train_indep_longcat_en.jsonl (1,440 pairs: 800 H2L + 640 G)
- Dev:   baselines/indep_detector_data/dev_indep_longcat_en.jsonl (160 pairs: 88 H2L + 72 G)
- Hard-asserts 0 paper-ID overlap against v2 train/dev, econ test, multidomain test, and train/dev.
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
    EXP24,
    MD,
    V1,
    collect_all_texts,
    load_jsonl,
    load_score_cache,
    save_score_cache,
)

INDEP_DIR = ROOT / "internal_only" / "training_data" / "indep_detector_data"
SLOT = "indep_roberta_large"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_paper_ids(rows: Sequence[Dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for r in rows:
        for k in ("doc_id", "arxiv_id"):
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


@torch.no_grad()
def evaluate_dev(
    model: torch.nn.Module,
    tokenizer: Any,
    dev_rows: Sequence[Dict[str, Any]],
    device: str,
    max_length: int = 512,
) -> Dict[str, Any]:
    model.eval()
    ex: List[Tuple[str, int, str]] = []
    for r in dev_rows:
        sub = r.get("subset", "?")
        ex.append((r["target_text"], 0, sub))
        ex.append((r["source_text"], 1, sub))

    probs: List[float] = []
    total_loss = 0.0
    for start in range(0, len(ex), 16):
        batch = ex[start : start + 16]
        texts = [x[0] for x in batch]
        y = torch.tensor([x[1] for x in batch], dtype=torch.long, device=device)
        enc = tokenizer(
            texts,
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
        total_loss += float(F.cross_entropy(logits.float(), y, reduction="sum").item())
        probs.extend(float(v) for v in F.softmax(logits.float(), dim=-1)[:, 1].detach().cpu().tolist())

    y_arr = np.asarray([x[1] for x in ex], dtype=np.int32)
    p_arr = np.asarray(probs, dtype=np.float64)
    sub_arr = [x[2] for x in ex]

    h = p_arr[y_arr == 0]
    a = p_arr[y_arr == 1]
    a_h2l = np.asarray([p for p, y, s in zip(probs, y_arr, sub_arr) if y == 1 and s == "H2L"])
    a_g = np.asarray([p for p, y, s in zip(probs, y_arr, sub_arr) if y == 1 and s == "G"])
    tau5 = float(np.quantile(h, 0.95))
    tau1 = float(np.quantile(h, 0.99))
    return {
        "loss": round(total_loss / max(len(ex), 1), 6),
        "auroc": round(compute_auroc(h, a), 6),
        "auroc_h2l": round(compute_auroc(h, a_h2l), 6) if a_h2l.size else None,
        "auroc_g": round(compute_auroc(h, a_g), 6) if a_g.size else None,
        "tpr_at_5pct_fpr": round(float(np.mean(a > tau5)), 6),
        "tpr_at_1pct_fpr": round(float(np.mean(a > tau1)), 6),
        "acc_at_0.5": round(float(np.mean((p_arr >= 0.5) == (y_arr == 1))), 6),
        "human_mean": round(float(h.mean()), 4),
        "ai_mean": round(float(a.mean()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="FacebookAI/roberta-large")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", default=str(DET_DIR / "checkpoints" / "indep_roberta_large_best"))
    parser.add_argument("--summary_path", default=str(DET_DIR / "results" / "indep_roberta_training.json"))
    parser.add_argument("--skip_inventory_score", action="store_true")
    parser.add_argument("--grad_ckpt", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
    t0 = time.time()

    train_rows = load_jsonl(INDEP_DIR / "train_indep_longcat_en.jsonl")
    dev_rows = load_jsonl(INDEP_DIR / "dev_indep_longcat_en.jsonl")

    # Independent zero-overlap assertions against all v2 train/dev and both test sets
    ind_tr_ids = extract_paper_ids(train_rows)
    ind_dv_ids = extract_paper_ids(dev_rows)
    assert len(ind_tr_ids & ind_dv_ids) == 0, "indep train & dev overlap!"

    for tag, p in (
        ("v2_train", MD / "data" / "train_quant_multidomain_en.jsonl"),
        ("v2_dev", MD / "data" / "dev_quant_multidomain_en.jsonl"),
        ("econ_dev_h", V1 / "data" / "raw_dev_sources_140.jsonl"),
        ("md_dev_h", MD / "data" / "raw_dev_multidomain.jsonl"),
        ("econ_test", V1 / "data" / "frozen_test_en.jsonl"),
        ("md_test", MD / "data" / "test_quant_multidomain_en.jsonl"),
    ):
        other_ids = extract_paper_ids(load_jsonl(p))
        assert len(ind_tr_ids & other_ids) == 0, f"Leakage: indep train & {tag} overlap!"
        assert len(ind_dv_ids & other_ids) == 0, f"Leakage: indep dev & {tag} overlap!"
    print(
        f"[indep isolation OK] train_papers={len(ind_tr_ids)} dev_papers={len(ind_dv_ids)} "
        f"zero overlap with all v2 train/dev/test/calib splits",
        flush=True,
    )

    train_ex: List[Tuple[str, int]] = []
    for r in train_rows:
        train_ex.append((r["target_text"], 0))
        train_ex.append((r["source_text"], 1))
    print(f"[indep data] train_ex={len(train_ex)} dev_pairs={len(dev_rows)} device={device}", flush=True)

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
    best_key = (-1.0, -1.0, -1e9)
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
                        f"[indep ep {epoch}/{args.epochs} step {step_idx}/{steps_per_epoch}] "
                        f"loss={running_loss / max(running_n, 1):.4f} elapsed={time.time() - ep_t0:.1f}s",
                        flush=True,
                    )

            if step_idx == eval_every_micro or is_last_micro:
                dev_m = evaluate_dev(model, tokenizer, dev_rows, device, max_length=args.max_length)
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
                    f"[indep eval {tag}] dev_auroc={dev_m['auroc']:.4f} "
                    f"(H2L={dev_m['auroc_h2l']:.4f}, G={dev_m['auroc_g']:.4f}) "
                    f"tpr@5%={dev_m['tpr_at_5pct_fpr']:.4f} loss={dev_m['loss']:.4f}",
                    flush=True,
                )
                key = (dev_m["auroc"], dev_m["tpr_at_5pct_fpr"], -dev_m["loss"])
                if key > best_key:
                    best_key = key
                    best_meta = rec
                    model.save_pretrained(out_dir)
                    tokenizer.save_pretrained(out_dir)
                    print(f"[indep saved best] -> {out_dir} ({tag})", flush=True)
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
            "roberta-large-independent-longcat25-1440pairs",
        )
        cache["scores"] = {}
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
            print(f"[indep score] {min(start + 400, len(keys))}/{len(keys)} elapsed={time.time() - ts0:.1f}s", flush=True)
        n_scored = len(cache["scores"])

    summary = {
        "slot": SLOT,
        "model_id": args.model_id,
        "checkpoint_dir": str(out_dir),
        "seed": args.seed,
        "epochs": args.epochs,
        "train_pairs": len(train_rows),
        "dev_pairs": len(dev_rows),
        "best_checkpoint": best_meta,
        "history": history,
        "n_scored": n_scored,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    sum_p = Path(args.summary_path)
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[indep ALL DONE] summary -> {sum_p}", flush=True)


if __name__ == "__main__":
    main()
