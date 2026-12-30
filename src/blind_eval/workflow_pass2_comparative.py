import asyncio
import json
import time
from pathlib import Path

V3_DIR = (next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir()) / "src/blind_eval")
B3_PATH = V3_DIR / "pass2_blind_batches_3.json"
B4_PATH = V3_DIR / "pass2_blind_batches_4.json"
CACHE_DIR = V3_DIR / "cache"
LOG_FILE = V3_DIR / "logs" / "pass2_runner.log"
AUDIT_FILE = CACHE_DIR / "audit_cids_pass2.jsonl"

ERR_COLS = ["E1_NUM", "E2_SIGN", "E3_BIND", "E4_DIR", "E5_SCOPE", "E6_CAUSE", "E7_LOC", "E8_ADD", "E9_OMIT", "E10_HEDGE"]

item_props = {"item": {"type": "string"}}
for ec in ERR_COLS:
    item_props[ec] = {"type": "string", "enum": ["", "Y"]}
item_props["FAITHFUL"] = {"type": "string", "enum": ["Y", "N"]}
item_props["FACT_SEVERITY"] = {"type": "string", "enum": ["NONE", "HARD", "NUANCE"]}
item_props["EDIT_QUALITY_DELTA"] = {"type": "string", "enum": ["IMPROVED", "PRESERVED", "MINOR_SLIP", "MAJOR_DEFECT"]}
item_props["evidence"] = {"type": "string"}

SCHEMA_P2 = {
    "type": "object",
    "properties": {
        "ratings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": item_props,
                "required": ["item"] + ERR_COLS + ["FAITHFUL", "FACT_SEVERITY", "EDIT_QUALITY_DELTA", "evidence"],
            },
        }
    },
    "required": ["ratings"],
}

RATERS = [
    ("raterA_neon_xhigh", "Gemini Neon (XHigh)", B3_PATH, CACHE_DIR / "pass2_raterA_neon_xhigh.jsonl"),
    ("raterB_carbon_high", "Gemini Carbon (High)", B4_PATH, CACHE_DIR / "pass2_raterB_carbon_high.jsonl"),
]

def append_log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {msg}\n")

def load_done(path: Path) -> set:
    done = set()
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done.add(json.loads(ln)["item"])
                except Exception:
                    pass
    return done

def save_rows(path: Path, rows: list) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def save_audit(rater: str, model_name: str, cid, items: list) -> None:
    if cid:
        with open(AUDIT_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"rater": rater, "model": model_name, "conversation_id": cid, "items": items}, ensure_ascii=False) + "\n")

def validate_and_normalize(res: dict, expected_ids: list):
    if not isinstance(res, dict) or not isinstance(res.get("ratings"), list):
        raise ValueError("Missing ratings array")
    by_id = {}
    for r in res["ratings"]:
        if not isinstance(r, dict):
            raise ValueError("Non-dict row")
        it = str(r.get("item", "")).strip()
        row = {"item": it}
        any_err = False
        for ec in ERR_COLS:
            v = str(r.get(ec, "") or "").strip().upper()
            if v not in ("", "Y"):
                raise ValueError(f"{it}: invalid {ec}={v!r}")
            row[ec] = v
            if v == "Y":
                any_err = True
        f = str(r.get("FAITHFUL", "")).strip().upper()
        sev = str(r.get("FACT_SEVERITY", "")).strip().upper()
        delta = str(r.get("EDIT_QUALITY_DELTA", "")).strip().upper()
        ev = str(r.get("evidence", "") or "").strip()
        if f not in ("Y", "N"):
            raise ValueError(f"{it}: invalid FAITHFUL={f!r}")
        if any_err and f != "N":
            raise ValueError(f"{it}: error flag set but FAITHFUL=Y")
        if (not any_err) and f != "Y":
            raise ValueError(f"{it}: no error flag set but FAITHFUL=N")
        if f == "Y":
            sev = "NONE"
            if delta not in ("IMPROVED", "PRESERVED", "MINOR_SLIP", "MAJOR_DEFECT"):
                raise ValueError(f"{it}: invalid delta={delta!r}")
        else:
            if sev not in ("HARD", "NUANCE"):
                sev = "HARD"
            delta = "MAJOR_DEFECT"
        if (f == "N" or delta in ("MINOR_SLIP", "MAJOR_DEFECT")) and not ev:
            raise ValueError(f"{it}: missing evidence for f={f}, delta={delta}")
        row["FAITHFUL"] = f
        row["FACT_SEVERITY"] = sev
        row["EDIT_QUALITY_DELTA"] = delta
        row["evidence"] = ev
        by_id[it] = row
    missing = [i for i in expected_ids if i not in by_id]
    if missing:
        raise ValueError(f"Missing items: {missing}")
    return [by_id[i] for i in expected_ids]

def build_prompt(chunk: list) -> str:
    blocks = []
    for x in chunk:
        blocks.append(
            f"### ITEM: {x['item']}\n"
            f"[SOURCE]\n{x['source']}\n\n"
            f"[REWRITE]\n{x['rewrite']}\n\n"
            f"[WORD_DIFF_HINTS (reference only; judge by full texts above)]\n{x['word_diff_hints']}"
        )
    body = "\n\n========================================\n\n".join(blocks)
    return (
        f"请严格按系统提示词中的【Pass 2 双文事实核查与相对编辑质量净变化准则】，逐条、逐句独立核查以下全部 {len(chunk)} 条样本。\n"
        f"严禁调用除 `finish` 以外的任何工具；请直接调用 `finish` 提交全部 {len(chunk)} 条结果。\n"
        f"务必自检：任一 `E1..E10='Y'` ⇔ `FAITHFUL='N'` 且 `EDIT_QUALITY_DELTA='MAJOR_DEFECT'`；`FAITHFUL='Y'` ⇔ `FACT_SEVERITY='NONE'`；凡 `FAITHFUL='N'` 或 `EDIT_QUALITY_DELTA` 为 `MINOR_SLIP`/`MAJOR_DEFECT` 时 `evidence` 必须非空。\n\n"
        f"{body}"
    )

sem = asyncio.Semaphore(22)
progress = {"raterA_neon_xhigh": 0, "raterB_carbon_high": 0}
failures = []

async def run_chunk_recursive(chunk: list, rater: str, model_name: str, cache_path: Path, depth: int = 0):
    expected_ids = [x["item"] for x in chunk]
    prompt = build_prompt(chunk)
    tag = f"P2 {rater[:6]} {expected_ids[0]}..{expected_ids[-1]}" if len(expected_ids) > 1 else f"P2 {rater[:6]} {expected_ids[0]}"
    last_err = None
    max_tries = 2 if len(chunk) > 1 else 3
    for attempt in range(max_tries):
        try:
            async with sem:
                a = agent(
                    prompt=prompt,
                    schema=SCHEMA_P2,
                    role=tag,
                    type_name="v3-pass2-comparative",
                    model=model_name,
                )
                res = await a
                save_audit(rater, model_name, getattr(a, "conversation_id", None), expected_ids)
            norm = validate_and_normalize(res, expected_ids)
            save_rows(cache_path, norm)
            progress[rater] += len(norm)
            if progress[rater] % 90 < len(norm):
                append_log(f"{rater}: {progress[rater]}/756 done")
            return len(norm)
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            append_log(f"RETRY {tag} (try {attempt+1}/{max_tries}, size={len(chunk)}): {last_err}")
            await asyncio.sleep(2 * (attempt + 1))

    if len(chunk) > 1 and depth < 3:
        mid = len(chunk) // 2
        append_log(f"SPLIT {tag} -> {mid} + {len(chunk)-mid}")
        c1 = await run_chunk_recursive(chunk[:mid], rater, model_name, cache_path, depth + 1)
        c2 = await run_chunk_recursive(chunk[mid:], rater, model_name, cache_path, depth + 1)
        return c1 + c2

    failures.append({"rater": rater, "items": expected_ids, "error": last_err})
    append_log(f"FAILED {tag}: {last_err}")
    return 0

phase("Pass 2 Comparative Faithfulness & Edit-Delta Review (756 items x 2 models)")
tasks_a, tasks_b = [], []
for rater, model_name, bpath, cache_path in RATERS:
    done = load_done(cache_path)
    progress[rater] = len(done)
    batches = json.loads(bpath.read_text(encoding="utf-8"))
    target_list = tasks_a if rater == "raterA_neon_xhigh" else tasks_b
    for b in batches:
        rem = [x for x in b if x["item"] not in done]
        if rem:
            target_list.append((rem, rater, model_name, cache_path))

interleaved = []
for i in range(max(len(tasks_a), len(tasks_b))):
    if i < len(tasks_a):
        interleaved.append(tasks_a[i])
    if i < len(tasks_b):
        interleaved.append(tasks_b[i])

append_log(f"Starting Pass 2 workflow: {len(interleaved)} pending batches (pre-done: {progress})")
log(f"Pass 2 starting: {len(interleaved)} batches (pre-done: A={progress['raterA_neon_xhigh']}, B={progress['raterB_carbon_high']})")

t0 = time.time()
await parallel(interleaved, lambda t: run_chunk_recursive(t[0], t[1], t[2], t[3]))
elapsed = round(time.time() - t0, 1)

final_a = len(load_done(RATERS[0][3]))
final_b = len(load_done(RATERS[1][3]))
summary = {"elapsed_sec": elapsed, "raterA_done": final_a, "raterB_done": final_b, "n_failures": len(failures), "failures": failures[:10]}
append_log(f"Pass 2 finished: {json.dumps(summary, ensure_ascii=False)}")
log(f"Pass 2 finished in {elapsed}s: RaterA={final_a}/756, RaterB={final_b}/756, failures={len(failures)}")
print(json.dumps(summary, ensure_ascii=False, indent=2))
