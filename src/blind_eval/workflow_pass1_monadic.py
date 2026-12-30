import asyncio
import json
import os
import time
from pathlib import Path

V3_DIR = (next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir()) / "src/blind_eval")
BATCHES_PATH = V3_DIR / "pass1_blind_batches_6.json"
CACHE_DIR = V3_DIR / "cache"
LOG_FILE = V3_DIR / "logs" / "pass1_runner.log"
AUDIT_FILE = CACHE_DIR / "audit_cids_pass1.jsonl"

SCHEMA_P1 = {
    "type": "object",
    "properties": {
        "ratings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item": {"type": "string"},
                    "score": {"type": "integer", "enum": [1, 2, 3, 4]},
                    "primary_issue": {
                        "type": "string",
                        "enum": [
                            "NONE",
                            "MINOR_STYLE",
                            "GRAMMAR_SYNTAX",
                            "COHERENCE_REF",
                            "REPETITION",
                            "MARKUP_TYPO_PLACEHOLDER",
                            "LOGIC_CONTRADICTION",
                        ],
                    },
                    "note": {"type": "string"},
                },
                "required": ["item", "score", "primary_issue", "note"],
            },
        }
    },
    "required": ["ratings"],
}

RATERS = [
    ("raterA_neon_xhigh", "Gemini Neon (XHigh)", CACHE_DIR / "pass1_raterA_neon_xhigh.jsonl"),
    ("raterB_carbon_high", "Gemini Carbon (High)", CACHE_DIR / "pass1_raterB_carbon_high.jsonl"),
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
            raise ValueError("Non-dict rating item")
        it = str(r.get("item", "")).strip()
        sc = r.get("score")
        iss = str(r.get("primary_issue", "")).strip()
        note = str(r.get("note", "") or "").strip()
        if sc not in (1, 2, 3, 4):
            raise ValueError(f"{it}: invalid score {sc}")
        if sc == 4:
            iss = "NONE"
            note = ""
        else:
            if iss == "NONE":
                iss = "MINOR_STYLE" if sc == 3 else "GRAMMAR_SYNTAX"
            if not note:
                raise ValueError(f"{it}: score={sc} missing non-empty note")
        by_id[it] = {"item": it, "score": sc, "primary_issue": iss, "note": note}
    missing = [i for i in expected_ids if i not in by_id]
    if missing:
        raise ValueError(f"Missing items in response: {missing}")
    return [by_id[i] for i in expected_ids]

def build_prompt(chunk: list) -> str:
    blocks = []
    for x in chunk:
        blocks.append(f"### ITEM: {x['item']}\nContext: {x['context_type']}\nTEXT:\n{x['text']}")
    body = "\n\n---\n\n".join(blocks)
    return (
        f"请严格按系统提示词中的【Pass 1 单文四级锚定量表】独立评审以下全部 {len(chunk)} 条英文定量科学段落。\n"
        f"严禁调用除 `finish` 以外的任何工具；请直接调用 `finish` 提交全部 {len(chunk)} 条的结构化评分结果（确保每条 `score <= 3` 均附 1 句具体问题 `note`，`score == 4` 时 `primary_issue='NONE'` 且 `note=''`）。\n\n"
        f"{body}"
    )

batches = json.loads(BATCHES_PATH.read_text(encoding="utf-8"))
sem = asyncio.Semaphore(20)
progress = {"raterA_neon_xhigh": 0, "raterB_carbon_high": 0}
failures = []

async def run_chunk_recursive(chunk: list, rater: str, model_name: str, cache_path: Path, depth: int = 0):
    expected_ids = [x["item"] for x in chunk]
    prompt = build_prompt(chunk)
    tag = f"P1 {rater[:6]} {expected_ids[0]}..{expected_ids[-1]}" if len(expected_ids) > 1 else f"P1 {rater[:6]} {expected_ids[0]}"
    last_err = None
    max_tries = 2 if len(chunk) > 1 else 3
    for attempt in range(max_tries):
        try:
            async with sem:
                a = agent(
                    prompt=prompt,
                    schema=SCHEMA_P1,
                    role=tag,
                    type_name="v3-pass1-monadic",
                    model=model_name,
                )
                res = await a
                save_audit(rater, model_name, getattr(a, "conversation_id", None), expected_ids)
            norm = validate_and_normalize(res, expected_ids)
            save_rows(cache_path, norm)
            progress[rater] += len(norm)
            if progress[rater] % 120 < len(norm):
                append_log(f"{rater}: {progress[rater]}/1008 done")
            return len(norm)
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            append_log(f"RETRY {tag} (try {attempt+1}/{max_tries}, size={len(chunk)}): {last_err}")
            await asyncio.sleep(2 * (attempt + 1))

    # Split chunk in half on persistent failure/timeout
    if len(chunk) > 1 and depth < 3:
        mid = len(chunk) // 2
        append_log(f"SPLIT {tag} -> {mid} + {len(chunk)-mid}")
        c1 = await run_chunk_recursive(chunk[:mid], rater, model_name, cache_path, depth + 1)
        c2 = await run_chunk_recursive(chunk[mid:], rater, model_name, cache_path, depth + 1)
        return c1 + c2

    failures.append({"rater": rater, "items": expected_ids, "error": last_err})
    append_log(f"FAILED {tag}: {last_err}")
    return 0

phase("Pass 1 Monadic Blind Review (1,008 items x 2 models)")
tasks = []
for rater, model_name, cache_path in RATERS:
    done = load_done(cache_path)
    progress[rater] = len(done)
    for b in batches:
        rem = [x for x in b if x["item"] not in done]
        if rem:
            tasks.append((rem, rater, model_name, cache_path))

# Interleave raterA and raterB tasks evenly
tasks_a = [t for t in tasks if t[1] == "raterA_neon_xhigh"]
tasks_b = [t for t in tasks if t[1] == "raterB_carbon_high"]
interleaved = []
for i in range(max(len(tasks_a), len(tasks_b))):
    if i < len(tasks_a):
        interleaved.append(tasks_a[i])
    if i < len(tasks_b):
        interleaved.append(tasks_b[i])

append_log(f"Starting Pass 1 workflow: {len(interleaved)} pending batches (already done: {progress})")
log(f"Pass 1 starting: {len(interleaved)} batches (pre-done: A={progress['raterA_neon_xhigh']}, B={progress['raterB_carbon_high']})")

t0 = time.time()
await parallel(interleaved, lambda t: run_chunk_recursive(t[0], t[1], t[2], t[3]))
elapsed = round(time.time() - t0, 1)

final_a = len(load_done(RATERS[0][2]))
final_b = len(load_done(RATERS[1][2]))
summary = {"elapsed_sec": elapsed, "raterA_done": final_a, "raterB_done": final_b, "n_failures": len(failures), "failures": failures[:10]}
append_log(f"Pass 1 finished: {json.dumps(summary, ensure_ascii=False)}")
log(f"Pass 1 finished in {elapsed}s: RaterA={final_a}/1008, RaterB={final_b}/1008, failures={len(failures)}")
print(json.dumps(summary, ensure_ascii=False, indent=2))
