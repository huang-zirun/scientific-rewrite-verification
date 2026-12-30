#!/usr/bin/env python3
"""Train an in-domain supervised AI-text detector (FacebookAI/roberta-large) on the
3,521-pair four-discipline quantitative scientific corpus.

Strict split hygiene:
- Train: internal_only/training_data/multidomain_v2/train_quant_multidomain_en.jsonl
         (target_text -> 0 human, source_text -> 1 AI)
- Dev (model selection only): internal_only/training_data/multidomain_v2/dev_quant_multidomain_en.jsonl
- Never touches frozen_test_en.jsonl or test_quant_multidomain_en.jsonl texts;
  only asserts zero paper-ID overlap at startup.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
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
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
W = ROOT / "work"
V1 = W / "261117-英文经管HIP微调与双层解码"
MD = W / "261117-跨学科定量实证语料扩充与微调"
DET = W / "261124-ACL2027保真改写论文补实验" / "detectors"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def extract_paper_ids(rows: Sequence[Dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for r in rows:
        for k in ("doc_id", "arxiv_id"):
            v = r.get(k)
            if v:
                out.add(str(v).replace("arxiv:", "").strip())
    return out


def compute_auroc(human_scores: Sequence[float], ai_scores: Sequence[float]) -> float:
    h = np.asarray(human_scores, dtype=np.float64)
    a = np.asarray(ai_scores, dtype=np.float64)
    diff = a[:, None] - h[None, :]
    return float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / (a.size * h.size))


def compute_eval_metrics(labels: Sequence[int], probs: Sequence[float], loss: float) -> Dict[str, Any]:
    y = np.asarray(labels, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    h = p[y == 0]
    a = p[y == 1]
    auroc = compute_auroc(h, a)
    tau5 = float(np.quantile(h, 0.95))
    tau1 = float(np.quantile(h, 0.99))
    tpr5 = float(np.mean(a > tau5))
    tpr1 = float(np.mean(a > tau1))
    acc05 = float(np.mean((p >= 0.5) == (y == 1)))
    return {
        "loss": round(float(loss), 6),
        "auroc": round(auroc, 6),
        "tpr_at_5pct_fpr": round(tpr5, 6),
        "tpr_at_1pct_fpr": round(tpr1, 6),
        "tau_5pct": round(tau5, 6),
        "tau_1pct": round(tau1, 6),
        "acc_at_0.5": round(acc05, 6),
        "human_mean": round(float(np.mean(h)), 6),
        "ai_mean": round(float(np.mean(a)), 6),
    }


def build_examples(rows: Sequence[Dict[str, Any]]) -> List[Tuple[str, int]]:
    examples: List[Tuple[str, int]] = []
    for r in rows:
        examples.append((r["target_text"], 0))  # human
        examples.append((r["source_text"], 1))  # AI draft
    return examples


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    tokenizer: Any,
    examples: Sequence[Tuple[str, int]],
    device: str,
    batch_size: int = 16,
    max_length: int = 512,
) -> Dict[str, Any]:
    model.eval()
    probs: List[float] = []
    labels: List[int] = []
    total_loss = 0.0
    total_n = 0
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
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
        loss = F.cross_entropy(logits.float(), y, reduction="sum")
        total_loss += float(loss.item())
        total_n += len(batch)
        p_ai = F.softmax(logits.float(), dim=-1)[:, 1].detach().cpu().tolist()
        probs.extend(float(v) for v in p_ai)
        labels.extend(x[1] for x in batch)
    return compute_eval_metrics(labels, probs, total_loss / max(total_n, 1))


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
    parser.add_argument(
        "--out_dir",
        default=str(DET / "checkpoints" / "indomain_roberta_large_best"),
    )
    parser.add_argument(
        "--summary_path",
        default=str(DET / "main" / "indomain_roberta_training.json"),
    )
    parser.add_argument("--grad_ckpt", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
    t0 = time.time()
    print(f"[init] model={args.model_id} device={device} seed={args.seed} epochs={args.epochs}", flush=True)

    train_rows = load_jsonl(MD / "data" / "train_quant_multidomain_en.jsonl")
    dev_rows = load_jsonl(MD / "data" / "dev_quant_multidomain_en.jsonl")
    econ_test_rows = load_jsonl(V1 / "data" / "frozen_test_en.jsonl")
    md_test_rows = load_jsonl(MD / "data" / "test_quant_multidomain_en.jsonl")

    # Paper-level isolation assertion
    tr_ids = extract_paper_ids(train_rows)
    dv_ids = extract_paper_ids(dev_rows)
    et_ids = extract_paper_ids(econ_test_rows)
    mt_ids = extract_paper_ids(md_test_rows)
    assert len(tr_ids & et_ids) == 0, "Leakage: train & econ_test overlap!"
    assert len(tr_ids & mt_ids) == 0, "Leakage: train & md_test overlap!"
    assert len(dv_ids & et_ids) == 0, "Leakage: dev & econ_test overlap!"
    assert len(dv_ids & mt_ids) == 0, "Leakage: dev & md_test overlap!"
    assert len(tr_ids & dv_ids) == 0, "Leakage: train & dev overlap!"
    print(
        f"[isolation OK] train_papers={len(tr_ids)} dev_papers={len(dv_ids)} "
        f"econ_test_papers={len(et_ids)} md_test_papers={len(mt_ids)} all overlaps=0",
        flush=True,
    )
    del econ_test_rows, md_test_rows

    train_ex = build_examples(train_rows)
    dev_ex = build_examples(dev_rows)
    print(f"[data] train_examples={len(train_ex)} dev_examples={len(dev_ex)}", flush=True)

    local_only = os.environ.get("HF_HUB_OFFLINE", "1") == "1"
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, local_files_only=local_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_id,
        num_labels=2,
        id2label={0: "human", 1: "ai"},
        label2id={"human": 0, "ai": 1},
        local_files_only=local_only,
    )
    model.to(device)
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
    best_key = (-1.0, -1.0, -1e9)  # (auroc, tpr_at_5pct_fpr, -loss)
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
                loss = F.cross_entropy(logits, y, label_smoothing=0.02)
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
                        f"[ep {epoch}/{args.epochs} step {step_idx}/{steps_per_epoch}] "
                        f"train_loss={running_loss / max(running_n, 1):.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.time() - ep_t0:.1f}s",
                        flush=True,
                    )

            if step_idx == eval_every_micro or is_last_micro:
                dev_m = evaluate(model, tokenizer, dev_ex, device=device, max_length=args.max_length)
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
                    f"[eval {tag}] dev_auroc={dev_m['auroc']:.4f} "
                    f"tpr@5%={dev_m['tpr_at_5pct_fpr']:.4f} tpr@1%={dev_m['tpr_at_1pct_fpr']:.4f} "
                    f"dev_loss={dev_m['loss']:.4f}",
                    flush=True,
                )
                key = (dev_m["auroc"], dev_m["tpr_at_5pct_fpr"], -dev_m["loss"])
                if key > best_key:
                    best_key = key
                    best_meta = rec
                    model.save_pretrained(out_dir)
                    tokenizer.save_pretrained(out_dir)
                    print(f"[saved best] -> {out_dir} ({tag})", flush=True)
                model.train()
                if device == "mps":
                    torch.mps.empty_cache()

    # Load best checkpoint and run cross-domain sanity check on RAID abstracts (diagnostic only)
    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

    best_model = AutoModelForSequenceClassification.from_pretrained(out_dir, local_files_only=True).to(device)
    raid_rows = load_jsonl(V1 / "data" / "raid_abstracts_paired_200.jsonl")
    raid_ex = [(r["text"], 0 if r["label"] == "human" else 1) for r in raid_rows]
    raid_m = evaluate(best_model, tokenizer, raid_ex, device=device, max_length=args.max_length)
    print(f"[raid_sanity] auroc={raid_m['auroc']:.4f} tpr@5%={raid_m['tpr_at_5pct_fpr']:.4f}", flush=True)

    summary = {
        "model_id": args.model_id,
        "checkpoint_dir": str(out_dir),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "max_length": args.max_length,
        "device": device,
        "train_pairs": len(train_rows),
        "dev_pairs": len(dev_rows),
        "best_checkpoint": best_meta,
        "raid_abstracts_200_diagnostic": raid_m,
        "history": history,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    Path(args.summary_path).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] summary -> {args.summary_path}", flush=True)


if __name__ == "__main__":
    main()
