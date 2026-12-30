#!/usr/bin/env python3
"""P1-1: Matched Qwen3-4B-Instruct LoRA Training + Decoding Pipeline (MLX, Apple M4 24GB).

Exact controlled comparison against our Qwen3-4B-Base LoRA (`exp_en_quant_multidomain_3k`):
- Same 3,521 training pairs + 159 dev pairs (`train_quant_multidomain_en.jsonl` / `dev_quant_multidomain_en.jsonl`)
- Same plain completion format `<source_text>...</source_text>\n\n<target_text>...</target_text>` (no chat template)
- Same LoRA rank=128, alpha=128, dropout=0.05 across all 7 linear layers
- Same effective batch size = 8 (`batch_size=1, grad_accum=8` + grad_checkpoint for safe 24GB M4 memory)
- Same lr=5e-5, warmup_ratio=0.05, cosine decay, total_steps=476 (1.08 epochs), seed=20261117
- Same decoding on all 465 test paragraphs (Econ 225 + 4-Disc 240):
  1. `instruct_lora_only`: single-pass paragraph decoding (T=0.65, top_p=0.92), directly matched to `Base LoRA Only`
  2. `instruct_lora_seg_cands`: K=4 initial temps [0.35, 0.60, 0.75, 0.88] + Stage 1 retry K_r=3 [0.25, 0.50, 0.68]
     for exact Stage 1+2 (`Instruct w/o Critic`) and Stage 1+2+3 (`Instruct Full`) evaluation!
  3. `twosided_human_instruct_lora_seg_cands`: optional 390 human drafts for two-sided human FPR check.

Run with `.venv-mlx/bin/python`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
V1 = ROOT / "supporting" / "econ_hip_v1"
MD = ROOT / "supporting" / "multidomain_v2"
EXP24 = ROOT / "data" / "results"
P1_DIR = EXP24 / "p1_experiments" / "instruct_lora"

for p in (
    V1 / "src" / "modeling",
    V1 / "src" / "eval",
    MD / "src",
    ROOT / "src" / "verifiers",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from segment_decoder import build_source_target_prompt, clean_generated_target, group_into_empirical_segments  # noqa: E402
from tier1_symbolic_en import check_tier1_segment, compute_net_change_rate  # noqa: E402
from train_lora_en import (  # noqa: E402
    encode_pair,
    eval_dev_splits,
    extract_pair_fields,
    hip_completion_loss,
    lr_at,
    make_epoch_microbatches,
    save_adapter_dir,
)


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def save_jsonl(p: Path, rows: Sequence[Dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    tmp.replace(p)


def train_instruct_lora(
    model_id: str,
    out_root: Path,
    batch_size: int = 1,
    grad_accum: int = 8,
    total_steps: int = 476,
    eval_every: int = 60,
    lr: float = 5e-5,
    seed: int = 20261117,
    skip_step0_eval: bool = False,
) -> Path:
    best_dir = out_root / "adapter_best"
    metrics_p = out_root / "training_metrics.json"
    if (best_dir / "adapters.safetensors").exists() and metrics_p.exists():
        print(f"[P1-1 Train] Found completed checkpoint at {best_dir}, skipping training.", flush=True)
        return best_dir

    if mx.metal.is_available():
        mx.set_wired_limit(min(int(14 * 1024**3), mx.device_info()["max_recommended_working_set_size"]))
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)

    out_root.mkdir(parents=True, exist_ok=True)
    train_rows = load_jsonl(MD / "data" / "train_quant_multidomain_en.jsonl")
    dev_rows = load_jsonl(MD / "data" / "dev_quant_multidomain_en.jsonl")

    t_load = time.time()
    model, tokenizer = load(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"[P1-1 Train] Loaded {model_id} in {time.time()-t_load:.2f}s", flush=True)

    train_enc = []
    for r in train_rows:
        src, tgt, _ = extract_pair_fields(r)
        if src and tgt:
            ids, off = encode_pair(tokenizer, src, tgt, max_length=1152)
            if len(ids) > off + 4:
                train_enc.append((ids, off))

    dev_items = []
    for r in dev_rows:
        src, tgt, prov = extract_pair_fields(r)
        if src and tgt:
            ids, off = encode_pair(tokenizer, src, tgt, max_length=1152)
            if len(ids) > off + 4:
                dev_items.append((ids, off, prov))

    eff_bs = batch_size * grad_accum
    print(f"[P1-1 Train] train={len(train_enc)} dev={len(dev_items)} bs={batch_size}x{grad_accum}={eff_bs} steps={total_steps}", flush=True)

    lora_keys = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    ]
    lora_parameters = {"rank": 128, "dropout": 0.05, "scale": 1.0, "keys": lora_keys}
    num_layers = len(model.layers)
    model.freeze()
    linear_to_lora_layers(model, num_layers, lora_parameters)
    grad_checkpoint(model.layers[0])

    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    total_params = sum(v.size for _, v in tree_flatten(model.parameters()))

    if skip_step0_eval:
        base_dev = {}
        base_dev_all = float("nan")
        print("[P1-1 Train] Step 0 eval skipped (fast mode; evaluating at milestones & final step).", flush=True)
    else:
        t_ev0 = time.time()
        base_dev = eval_dev_splits(model, dev_items, batch_size=4, max_length=1152)
        base_dev_all = base_dev["all"]
        print(f"[P1-1 Train] Step 0 (base): dev_loss={base_dev_all:.5f} ppl={math.exp(base_dev_all):.4f} ({time.time()-t_ev0:.1f}s)", flush=True)

    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)
    loss_and_grad = nn.value_and_grad(model, hip_completion_loss)
    state = [model.state, optimizer.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def compiled_step(batch, offsets, prev_grad, do_update):
        (lval, toks), grad = loss_and_grad(model, batch, offsets)
        if prev_grad is not None:
            grad = tree_map(lambda x, y: x + y, grad, prev_grad)
        if do_update:
            grad = tree_map(lambda x: x / float(grad_accum), grad)
            optimizer.update(model, grad)
            grad = None
        return lval, toks, grad

    model.train()
    eval_milestones = set(range(eval_every, total_steps + 1, eval_every))
    eval_milestones.add(max(1, int(round(len(train_enc) / eff_bs))))
    eval_milestones.add(total_steps)

    best_dev_loss = float("inf")
    best_step = 0
    eval_history: List[Dict[str, Any]] = []
    if not skip_step0_eval:
        eval_history.append({
            "step": 0,
            "epochs_equivalent": 0.0,
            "dev_all_loss": round(base_dev_all, 5),
            "dev_all_ppl": round(math.exp(base_dev_all), 4),
            "splits": {k: round(v, 5) for k, v in base_dev.items()},
        })
    train_log: List[Dict[str, Any]] = []

    global_step = 0
    running_nll = 0.0
    running_toks = 0.0
    started = time.time()
    mx.reset_peak_memory()
    micro_queue: List[Any] = []

    while global_step < total_steps:
        while len(micro_queue) < grad_accum:
            micro_queue.extend(make_epoch_microbatches(train_enc, batch_size, rng, max_length=1152))
        cur_lr = lr_at(global_step, total_steps, lr, warmup_ratio=0.05)
        optimizer.learning_rate = cur_lr
        g_acc = None
        for sub_i in range(grad_accum):
            arr, offs = micro_queue.pop(0)
            do_upd = sub_i == (grad_accum - 1)
            lval, toks, g_acc = compiled_step(mx.array(arr), mx.array(offs), g_acc, do_upd)
            mx.eval(state, lval, toks, g_acc)
            running_nll += float(lval) * float(toks)
            running_toks += float(toks)

        global_step += 1
        if global_step % 15 == 0 or global_step == total_steps:
            rec = {
                "step": global_step,
                "train_loss": round(running_nll / max(running_toks, 1.0), 5),
                "lr": round(cur_lr, 8),
                "tokens": int(running_toks),
                "elapsed_sec": round(time.time() - started, 1),
                "peak_mem_gb": round(mx.get_peak_memory() / 1e9, 2),
            }
            train_log.append(rec)
            print(f"[P1-1 Train] {json.dumps(rec)}", flush=True)
            running_nll = 0.0
            running_toks = 0.0
            mx.clear_cache()

        if global_step in eval_milestones:
            t_ev = time.time()
            mx.clear_cache()
            d_res = eval_dev_splits(model, dev_items, batch_size=4, max_length=1152)
            d_all = d_res["all"]
            ev_rec = {
                "step": global_step,
                "epochs_equivalent": round((global_step * eff_bs) / len(train_enc), 3),
                "dev_all_loss": round(d_all, 5),
                "dev_all_ppl": round(math.exp(d_all), 4),
                "splits": {k: round(v, 5) for k, v in d_res.items()},
                "eval_sec": round(time.time() - t_ev, 1),
            }
            eval_history.append(ev_rec)
            print(f"[P1-1 EVAL] {json.dumps(ev_rec)}", flush=True)
            if d_all < best_dev_loss:
                best_dev_loss = d_all
                best_step = global_step
                save_adapter_dir(best_dir, model, tokenizer, num_layers, lora_parameters)

    save_adapter_dir(out_root / "adapter_final", model, tokenizer, num_layers, lora_parameters)
    summary = {
        "exp_name": "qwen3_4b_instruct_lora_matched",
        "model_id": model_id,
        "train_rows": len(train_enc),
        "dev_rows": len(dev_items),
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": eff_bs,
        "total_steps": total_steps,
        "best_step_by_dev_all": best_step,
        "best_dev_all_loss": round(best_dev_loss, 5),
        "best_dev_all_ppl": round(math.exp(best_dev_loss), 4),
        "base_dev_all_loss": None if skip_step0_eval else round(base_dev_all, 5),
        "base_dev_all_ppl": None if skip_step0_eval else round(math.exp(base_dev_all), 4),
        "trainable_params": trainable,
        "total_params": total_params,
        "wall_clock_sec": round(time.time() - started, 1),
        "peak_mem_gb": round(mx.get_peak_memory() / 1e9, 2),
        "eval_history": eval_history,
        "train_log": train_log,
    }
    metrics_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[P1-1 Train DONE] best_step={best_step} ppl={summary['best_dev_all_ppl']} wall={summary['wall_clock_sec']}s", flush=True)
    del model, tokenizer, optimizer
    mx.clear_cache()
    gc.collect()
    return best_dir


def fast_batch_generate_units(
    model: Any,
    tokenizer: Any,
    units: Sequence[str],
    temperatures: Sequence[float],
    top_p: float = 0.92,
    batch_size: int = 24,
    label: str = "gen",
) -> tuple[List[List[str]], int]:
    n_units = len(units)
    k_num = len(temperatures)
    out_grid: List[List[str]] = [["" for _ in range(k_num)] for _ in range(n_units)]
    if n_units == 0 or k_num == 0:
        return out_grid, 0

    prompts = [build_source_target_prompt(u) for u in units]
    tok_lists = [tokenizer.encode(p)[:1024] for p in prompts]
    order = sorted(range(n_units), key=lambda i: len(tok_lists[i]))
    gen_toks = 0

    for k_idx, temp in enumerate(temperatures):
        t_k = time.time()
        sampler = make_sampler(temp=float(temp), top_p=top_p) if temp > 0.0 else make_sampler(temp=0.0)
        for b_start in range(0, n_units, batch_size):
            b_idx = order[b_start : b_start + batch_size]
            b_toks = [tok_lists[i] for i in b_idx]
            max_in = max(len(t) for t in b_toks)
            content_toks = max(max_in - 14, 10)
            max_new = min(max(int(content_toks * 1.32) + 18, 44), 380)
            resp = batch_generate(
                model,
                tokenizer,
                b_toks,
                max_tokens=max_new,
                sampler=sampler,
                prefill_batch_size=len(b_toks),
                completion_batch_size=len(b_toks),
            )
            for local_i, u_i in enumerate(b_idx):
                raw = resp.texts[local_i]
                gen_toks += len(tokenizer.encode(raw, add_special_tokens=False))
                cleaned = clean_generated_target(raw)
                out_grid[u_i][k_idx] = cleaned if cleaned else units[u_i]
            mx.clear_cache()
        print(f"  [{label}] temp {k_idx+1}/{k_num} ({temp}) across {n_units} units done in {time.time()-t_k:.1f}s", flush=True)
    return out_grid, gen_toks


def decode_all_465(model_id: str, adapter_dir: Path, out_root: Path) -> None:
    if mx.metal.is_available():
        mx.set_wired_limit(min(int(14 * 1024**3), mx.device_info()["max_recommended_working_set_size"]))
    mx.random.seed(20261117)

    gen_dir = out_root / "generations"
    cand_dir = out_root / "raw_segment_cands"
    gen_dir.mkdir(parents=True, exist_ok=True)
    cand_dir.mkdir(parents=True, exist_ok=True)

    # Canonical input order from existing frozen ours_three_tier files
    econ_ref = load_jsonl(EXP24 / "three_tier/generations/econ_ours_three_tier.jsonl")
    md_ref = load_jsonl(EXP24 / "three_tier/generations/md_ours_three_tier.jsonl")
    econ_h = load_jsonl(V1 / "data/frozen_test_en.jsonl")
    md_h = load_jsonl(MD / "data/test_quant_multidomain_en.jsonl")

    model, tokenizer = load(model_id, adapter_path=str(adapter_dir))
    print(f"[P1-1 Decode] Loaded {model_id} + {adapter_dir}", flush=True)

    # 1. Single-pass paragraph decoding (matched to Base LoRA Only: T=0.65, top_p=0.92)
    for tag, ref_rows in (("econ", econ_ref), ("md", md_ref)):
        out_p = gen_dir / f"{tag}_instruct_lora_only.jsonl"
        if out_p.exists():
            print(f"[P1-1 Decode] Cached {out_p.name}", flush=True)
            continue
        t0 = time.time()
        inputs = [r["input_text"] for r in ref_rows]
        grid, ntok = fast_batch_generate_units(model, tokenizer, inputs, [0.65], top_p=0.92, batch_size=16, label=f"{tag}_sft_only")
        rows_out = []
        for r, cand_row in zip(ref_rows, grid):
            rows_out.append({
                "eval_id": r["eval_id"],
                "discipline": r["discipline"],
                "subset": r["subset"],
                "input_text": r["input_text"],
                "output_text": cand_row[0],
                "meta": {"mode": "instruct_lora_only", "wall_sec_total": round(time.time() - t0, 2), "gen_tokens": ntok},
            })
        save_jsonl(out_p, rows_out)
        print(f"[P1-1 Decode] Saved {out_p.name} ({len(rows_out)} rows) in {time.time()-t0:.1f}s", flush=True)

    # 2. Segment-level K=4 + Stage-1 conditional K_r=3 candidate pools (matched to Base LoRA Stage 1+2+3)
    init_temps = [0.35, 0.60, 0.75, 0.88]
    retry_temps = [0.25, 0.50, 0.68]

    def dump_seg_cands(tag: str, paragraphs: List[str], meta_rows: List[Dict[str, Any]]) -> None:
        out_p = cand_dir / f"{tag}_seg_cands.json"
        if out_p.exists():
            print(f"[P1-1 Decode] Cached {out_p.name}", flush=True)
            return
        t0 = time.time()
        spans: List[List[int]] = []
        flat_segs: List[str] = []
        for p in paragraphs:
            segs = group_into_empirical_segments(p)
            st = len(flat_segs)
            flat_segs.extend(segs)
            spans.append([st, len(flat_segs)])
        init_grid, tok1 = fast_batch_generate_units(model, tokenizer, flat_segs, init_temps, top_p=0.92, batch_size=24, label=f"{tag}_init")
        need_retry = []
        for si, s_orig in enumerate(flat_segs):
            ok = sum(
                1 for c in init_grid[si]
                if check_tier1_segment(s_orig, c, min_len_ratio=0.70, max_len_ratio=1.32, strict_acronyms=False, forbid_ai_cliches=True)["passed"]
                and compute_net_change_rate(s_orig, c) >= 0.08
            )
            if ok < 2:
                need_retry.append(si)
        retry_units = [flat_segs[i] for i in need_retry]
        retry_sub, tok2 = fast_batch_generate_units(model, tokenizer, retry_units, retry_temps, top_p=0.90, batch_size=24, label=f"{tag}_retry")
        rmap = {idx: row for idx, row in zip(need_retry, retry_sub)}
        full_grid = [init_grid[i] + rmap.get(i, []) for i in range(len(flat_segs))]
        payload = {
            "tag": tag,
            "n_paragraphs": len(paragraphs),
            "meta_rows": meta_rows,
            "spans": spans,
            "flat_segs": flat_segs,
            "cand_grid": full_grid,
            "mlx_wall_sec": round(time.time() - t0, 2),
            "generated_tokens": tok1 + tok2,
        }
        out_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        print(f"[P1-1 Decode] Saved {out_p.name} ({len(flat_segs)} units, retry={len(need_retry)}) in {time.time()-t0:.1f}s", flush=True)

    dump_seg_cands(
        "econ_instruct",
        [r["input_text"] for r in econ_ref],
        [{"eval_id": r["eval_id"], "discipline": r["discipline"], "subset": r["subset"]} for r in econ_ref],
    )
    dump_seg_cands(
        "md_instruct",
        [r["input_text"] for r in md_ref],
        [{"eval_id": r["eval_id"], "discipline": r["discipline"], "subset": r["subset"]} for r in md_ref],
    )
    # 3. Two-sided human drafts (150 Econ + 240 4-Disc)
    dump_seg_cands(
        "twosided_human_econ_instruct",
        [r["human_text"] for r in econ_h],
        [{"eval_id": r["sample_id"], "discipline": "econ_fin", "subset": "human"} for r in econ_h],
    )
    dump_seg_cands(
        "twosided_human_md_instruct",
        [r["human_text"] for r in md_h],
        [{"eval_id": r["sample_id"], "discipline": r.get("discipline", "?"), "subset": "human"} for r in md_h],
    )
    del model, tokenizer
    mx.clear_cache()
    gc.collect()


def resolve_local_model_path(model_id: str) -> str:
    p = Path(model_id)
    if (p / "config.json").exists():
        return str(p)
    repo_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if repo_dir.exists():
        snaps = sorted([s for s in repo_dir.iterdir() if (s / "config.json").exists()])
        if snaps:
            return str(snaps[-1])
    return model_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="Qwen/Qwen3-4B")
    ap.add_argument("--out_root", type=Path, default=P1_DIR)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--total_steps", type=int, default=476)
    ap.add_argument("--eval_every", type=int, default=60)
    ap.add_argument("--skip_decode", action="store_true")
    args = ap.parse_args()

    resolved_model = resolve_local_model_path(args.model_id)
    print(f"[P1-1] Resolved model path: {resolved_model}", flush=True)

    best_dir = train_instruct_lora(
        model_id=resolved_model,
        out_root=args.out_root,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        total_steps=args.total_steps,
        eval_every=args.eval_every,
    )
    if not args.skip_decode:
        decode_all_465(resolved_model, best_dir, args.out_root)


if __name__ == "__main__":
    main()
