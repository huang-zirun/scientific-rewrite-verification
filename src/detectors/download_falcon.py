#!/usr/bin/env python3
"""Resume and verify HuggingFace downloads for tiiuae/falcon-7b and tiiuae/falcon-7b-instruct."""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

from huggingface_hub import snapshot_download

REPOS = [
    "tiiuae/falcon-7b",
    "tiiuae/falcon-7b-instruct",
]
ALLOW = ["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt"]
MAX_RETRIES = 25


def verify_repo(path_str: str) -> bool:
    p = Path(path_str)
    s1 = p / "model-00001-of-00002.safetensors"
    s2 = p / "model-00002-of-00002.safetensors"
    cfg = p / "config.json"
    tok = p / "tokenizer.json"
    ok = s1.exists() and s2.exists() and cfg.exists() and tok.exists()
    print(
        f"[verify] {p.parent.parent.name}: s1={s1.exists()} ({s1.stat().st_size if s1.exists() else 0}), "
        f"s2={s2.exists()} ({s2.stat().st_size if s2.exists() else 0}), cfg={cfg.exists()}, tok={tok.exists()}",
        flush=True,
    )
    return ok


def main() -> int:
    for rid in REPOS:
        print(f"[start] {rid} at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                p = snapshot_download(
                    rid,
                    allow_patterns=ALLOW,
                    max_workers=2,
                )
                if verify_repo(p):
                    print(f"[done] {rid} -> {p}", flush=True)
                    break
                else:
                    print(f"[warn] {rid} missing expected files on attempt {attempt}", flush=True)
            except Exception as e:
                print(
                    f"[error] {rid} attempt {attempt}/{MAX_RETRIES}: {type(e).__name__}: {e}",
                    flush=True,
                )
                traceback.print_exc()
                sys.stdout.flush()
            time.sleep(min(5 * attempt, 30))
        else:
            print(f"[FAIL] {rid} failed after {MAX_RETRIES} retries", flush=True)
            return 1
    print(f"[ALL DONE] {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
