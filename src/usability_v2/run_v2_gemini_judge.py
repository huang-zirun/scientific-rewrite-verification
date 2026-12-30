#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the exact frozen external blind strong-model Judge (`gemini-4-neon-medium` via `agy`)
on `usability_v2` generations, reusing the global SHA-1 cache (`full465_gemini_4_neon_medium_cache.jsonl`)
plus a dedicated v2 cache (`usability_v2/cache/v2_gemini_judge_cache.jsonl`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
EXP24 = ROOT / "data" / "results"
BASE_SRC = EXP24 / "baselines" / "src"
V2_DIR = EXP24 / "usability_v2"
V2_CACHE = V2_DIR / "cache"
V2_GEN = V2_DIR / "generations"
V2_RES = V2_DIR / "results"

if str(BASE_SRC) not in sys.path:
    sys.path.insert(0, str(BASE_SRC))

from blind_llm_judge import ERR_COLS, JUDGE_PROMPT_TEMPLATE, call_judge_agy  # noqa: E402
from run_full465_gemini_judge import seed_existing_annotation_cache  # noqa: E402


def pair_sha1(s: str, r: str) -> str:
    return hashlib.sha1((s.strip() + "\n<SEP>\n" + r.strip()).encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_all_judge_caches() -> Dict[str, Dict[str, Any]]:
    jc = seed_existing_annotation_cache()
    for p in (
        EXP24 / "baselines/results/blind_judge/full465_gemini_4_neon_medium_cache.jsonl",
        V2_CACHE / "v2_gemini_judge_cache.jsonl",
    ):
        for r in load_jsonl(p):
            if r.get("api_ok") and r.get("pair_sha1"):
                jc[r["pair_sha1"]] = r
    return jc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, nargs="+", required=True)
    ap.add_argument("--model", default="gemini-4-neon-medium")
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--tag", default="v2_judge")
    args = ap.parse_args()

    V2_CACHE.mkdir(parents=True, exist_ok=True)
    V2_RES.mkdir(parents=True, exist_ok=True)

    cache_p = V2_CACHE / "v2_gemini_judge_cache.jsonl"
    jcache = load_all_judge_caches()

    all_files: List[tuple[Path, List[Dict[str, Any]]]] = []
    todo: Dict[str, tuple[str, str]] = {}
    for jp in args.jsonl:
        rows = load_jsonl(jp)
        all_files.append((jp, rows))
        for r in rows:
            sh = pair_sha1(r["input_text"], r["output_text"])
            if sh not in jcache and sh not in todo:
                todo[sh] = (r["input_text"], r["output_text"])

    print(f"[V2 GeminiJudge/{args.tag}] files={len(all_files)} cached={len(jcache)} uncached_pairs={len(todo)}", flush=True)
    lock = threading.Lock()
    t0 = time.time()
    n_fail = 0

    def _run_one(sh: str, src: str, rew: str) -> Dict[str, Any]:
        prompt = JUDGE_PROMPT_TEMPLATE.format(source=src, rewrite=rew)
        last_err = ""
        for att in range(1, 5):
            try:
                parsed, meta = call_judge_agy(prompt, model=args.model)
                return {"pair_sha1": sh, "api_ok": True, "attempts": att, **parsed, **meta}
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
                time.sleep(min(2.0 * att, 8.0))
        return {"pair_sha1": sh, "api_ok": False, "attempts": 4, "error": last_err}

    if todo:
        with cache_p.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
                futs = {ex.submit(_run_one, sh, s, r): sh for sh, (s, r) in todo.items()}
                done_c = 0
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    with lock:
                        if rec.get("api_ok"):
                            jcache[rec["pair_sha1"]] = rec
                        else:
                            n_fail += 1
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        done_c += 1
                        if done_c % 10 == 0 or done_c == len(todo):
                            print(f"  [Judge {args.tag}] {done_c}/{len(todo)} done (fails={n_fail}, {time.time()-t0:.1f}s)", flush=True)

    summary = {}
    for jp, rows in all_files:
        n = len(rows)
        kf = sum(1 for r in rows if jcache.get(pair_sha1(r["input_text"], r["output_text"]), {}).get("FAITHFUL") == "Y")
        ku = sum(1 for r in rows if jcache.get(pair_sha1(r["input_text"], r["output_text"]), {}).get("USABLE") == "Y")
        errs = {e: sum(1 for r in rows if jcache.get(pair_sha1(r["input_text"], r["output_text"]), {}).get(e)) for e in ERR_COLS}
        summary[jp.name] = {
            "n": n,
            "faithful_k": kf,
            "faithful_pct": round(kf / max(n, 1) * 100, 1),
            "usable_k": ku,
            "usable_pct": round(ku / max(n, 1) * 100, 1),
            "errors": errs,
        }
        print(f"  [{jp.name}] Faithful={kf}/{n} ({kf/max(n,1)*100:.1f}%) | Usable={ku}/{n} ({ku/max(n,1)*100:.1f}%)", flush=True)

    out_p = V2_RES / f"judge_{args.tag}_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
