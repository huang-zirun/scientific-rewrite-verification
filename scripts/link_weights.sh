#!/usr/bin/env bash
set -euo pipefail

# Symlink (and reassemble chunked *.part_* files if present) locally downloaded/mounted ACL-2027-Weights.
# Usage:
#   ./scripts/link_weights.sh /path/to/ACL-2027-Weights [--verify] [--reassemble]
#
# --reassemble: concatenate *.part_000, *.part_001, ... into the target filename after SHA-256 verification.
# --verify:     verify SHA-256 checksums against models/manifest.json.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO_ROOT/models/manifest.json"
SRC_DIR=""
DO_VERIFY=0
DO_REASSEMBLE=0

for arg in "$@"; do
  if [[ "$arg" == "--verify" ]]; then
    DO_VERIFY=1
  elif [[ "$arg" == "--reassemble" ]]; then
    DO_REASSEMBLE=1
  elif [[ -z "$SRC_DIR" ]]; then
    SRC_DIR="$arg"
  else
    echo "Unknown argument: $arg" >&2
    exit 1
  fi
done

if [[ -z "$SRC_DIR" || ! -d "$SRC_DIR" || ! -f "$MANIFEST" ]]; then
  echo "Usage: $0 /path/to/ACL-2027-Weights [--verify] [--reassemble]" >&2
  exit 1
fi

SRC_ABS="$(cd "$SRC_DIR" && pwd)"

python3 - "$REPO_ROOT" "$SRC_ABS" "$MANIFEST" "$DO_VERIFY" "$DO_REASSEMBLE" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

repo_root = Path(sys.argv[1])
src_abs = Path(sys.argv[2])
manifest = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
do_verify = sys.argv[4] == "1"
do_reassemble = sys.argv[5] == "1"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


linked = 0
missing = 0
errors = 0

for ck in manifest["checkpoints"]:
    src_ck = src_abs / ck["drive_path"]
    dst_ck = repo_root / ck["repo_target_path"]
    if not src_ck.is_dir():
        print(f"[MISSING] {ck['drive_path']} (expected at {src_ck})")
        missing += 1
        continue

    if do_reassemble:
        for f in ck["files"]:
            if "parts" not in f:
                continue
            target_file = src_ck / f["path"]
            if target_file.is_file() and target_file.stat().st_size == f["size_bytes"]:
                print(f"  [OK] already reassembled: {target_file.name}")
                continue
            part_dir = target_file.parent
            tmp_out = target_file.with_suffix(target_file.suffix + ".tmp")
            full_h = hashlib.sha256()
            print(f"  [REASSEMBLE] {ck['drive_path']}/{f['path']} ({len(f['parts'])} parts)...")
            with tmp_out.open("wb") as out:
                for pt in sorted(f["parts"], key=lambda x: x["index"]):
                    pp = part_dir / pt["name"]
                    if not pp.is_file():
                        print(f"  [MISSING PART] {pp}")
                        errors += 1
                        tmp_out.unlink(missing_ok=True)
                        break
                    data_h = hashlib.sha256()
                    with pp.open("rb") as pf:
                        for buf in iter(lambda: pf.read(8 * 1024 * 1024), b""):
                            data_h.update(buf)
                            full_h.update(buf)
                            out.write(buf)
                    if data_h.hexdigest() != pt["sha256"]:
                        print(f"  [PART SHA256 MISMATCH] {pp}")
                        errors += 1
                        tmp_out.unlink(missing_ok=True)
                        break
                else:
                    if full_h.hexdigest() != f["sha256"]:
                        print(f"  [FULL SHA256 MISMATCH] {target_file}")
                        errors += 1
                        tmp_out.unlink(missing_ok=True)
                    else:
                        tmp_out.replace(target_file)
                        print(f"  [REASSEMBLED OK] {target_file}")

    dst_ck.parent.mkdir(parents=True, exist_ok=True)
    if dst_ck.is_symlink() or dst_ck.exists():
        if dst_ck.is_symlink() and dst_ck.resolve() == src_ck.resolve():
            print(f"[OK] already linked: {ck['repo_target_path']} -> {src_ck}")
        else:
            print(f"[SKIP] destination exists: {dst_ck}")
            continue
    else:
        os.symlink(src_ck, dst_ck)
        print(f"[LINKED] {ck['repo_target_path']} -> {src_ck}")
    linked += 1

    if do_verify:
        for f in ck["files"]:
            fp = src_ck / f["path"]
            if fp.is_file():
                if sha256(fp) != f["sha256"]:
                    print(f"  [SHA256 MISMATCH] {fp}")
                    errors += 1
            elif "parts" in f:
                for pt in f["parts"]:
                    pp = fp.parent / pt["name"]
                    if not pp.is_file() or sha256(pp) != pt["sha256"]:
                        print(f"  [PART VERIFY FAIL] {pp}")
                        errors += 1
            else:
                print(f"  [MISSING FILE] {fp}")
                errors += 1
        print(f"  [VERIFIED] {ck['drive_path']}")

print(f"\nSummary: linked/ok={linked}, missing_dirs={missing}, errors={errors}")
if errors:
    sys.exit(2)
PY
