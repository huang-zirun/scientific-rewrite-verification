import asyncio
import json
import time
from pathlib import Path

V3_DIR = (next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir()) / "src/blind_eval")
B1_PATH = V3_DIR / "pass1_blind_batches_16.json"
B2_PATH = V3_DIR / "pass2_blind_batches_8.json"
CACHE_DIR = V3_DIR / "cache"
LOG_FILE = V3_DIR / "logs" / "medium_all_runner.log"
AUDIT_P1 = CACHE_DIR / "audit_cids_pass1_medium.jsonl"
AUDIT_P2 = CACHE_DIR / "audit_cids_pass2_medium.jsonl"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

VALID_ISSUES = {
    "NONE", "MINOR_STYLE", "GRAMMAR_SYNTAX", "COHERENCE_REF",
    "REPETITION", "MARKUP_TYPO_PLACEHOLDER", "LOGIC_CONTRADICTION",
}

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
                    "primary_issue": {"type": "string", "enum": sorted(VALID_ISSUES)},
                    "note": {"type": "string"},
                },
                "required": ["item", "score", "primary_issue", "note"],
            },
        }
    },
    "required": ["ratings"],
}

ERR_COLS = ["E1_NUM", "E2_SIGN", "E3_BIND", "E4_DIR", "E5_SCOPE", "E6_CAUSE", "E7_LOC", "E8_ADD", "E9_OMIT", "E10_HEDGE"]
p2_props = {"item": {"type": "string"}}
for ec in ERR_COLS:
    p2_props[ec] = {"type": "string", "description": "Fill 'Y' if triggered, else '' (empty string)."}
p2_props["FAITHFUL"] = {"type": "string", "enum": ["Y", "N"]}
p2_props["FACT_SEVERITY"] = {"type": "string", "enum": ["NONE", "HARD", "NUANCE"]}
p2_props["EDIT_QUALITY_DELTA"] = {"type": "string", "enum": ["IMPROVED", "PRESERVED", "MINOR_SLIP", "MAJOR_DEFECT"]}
p2_props["evidence"] = {"type": "string"}

SCHEMA_P2 = {
    "type": "object",
    "properties": {
        "ratings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": p2_props,
                "required": ["item"] + ERR_COLS + ["FAITHFUL", "FACT_SEVERITY", "EDIT_QUALITY_DELTA", "evidence"],
            },
        }
    },
    "required": ["ratings"],
}

RATERS_P1 = [
    ("raterA_neon_medium", "Gemini Neon (Medium)", CACHE_DIR / "pass1_raterA_neon_medium.jsonl"),
    ("raterB_carbon_medium", "Gemini Carbon (Medium)", CACHE_DIR / "pass1_raterB_carbon_medium.jsonl"),
]

RATERS_P2 = [
    ("raterA_neon_medium", "Gemini Neon (Medium)", CACHE_DIR / "pass2_raterA_neon_medium.jsonl"),
    ("raterB_carbon_medium", "Gemini Carbon (Medium)", CACHE_DIR / "pass2_raterB_carbon_medium.jsonl"),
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


def save_audit(audit_file: Path, rater: str, model_name: str, cid, items: list) -> None:
    if cid:
        with open(audit_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({"rater": rater, "model": model_name, "conversation_id": cid, "items": items}, ensure_ascii=False) + "\n")


def validate_p1(res: dict, expected_ids: list) -> list:
    if not isinstance(res, dict) or not isinstance(res.get("ratings"), list):
        raise ValueError("Missing ratings array")
    by_id = {}
    for r in res["ratings"]:
        if not isinstance(r, dict):
            raise ValueError("Non-dict row")
        it = str(r.get("item", "")).strip()
        sc = int(r.get("score"))
        if sc not in (1, 2, 3, 4):
            raise ValueError(f"{it}: invalid score {sc}")
        iss = str(r.get("primary_issue", "")).strip().upper()
        if iss not in VALID_ISSUES:
            raise ValueError(f"{it}: invalid primary_issue {iss}")
        note = str(r.get("note", "") or "").strip()
        if sc == 4:
            iss = "NONE"
            note = ""
        elif sc <= 3 and not note:
            raise ValueError(f"{it}: score={sc} requires concise note")
        by_id[it] = {"item": it, "score": sc, "primary_issue": iss, "note": note}
    missing = [i for i in expected_ids if i not in by_id]
    if missing:
        raise ValueError(f"Missing items: {missing}")
    return [by_id[i] for i in expected_ids]


def validate_p2(res: dict, expected_ids: list) -> list:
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
            if v in ("N", "NO", "NONE", "FALSE", "0"):
                v = ""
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


def build_p1_prompt(chunk: list) -> str:
    blocks = [f"### ITEM: {x['item']}\n[CONTEXT_TYPE]: {x['context_type']}\n[TEXT]\n{x['text']}" for x in chunk]
    return (
        f"请按系统提示词【Pass 1 单文盲评准则】独立评定以下 {len(chunk)} 段文本（1-4分）。"
        f"严禁调用除 `finish` 外的任何工具；`score==4` 时 `primary_issue='NONE'` 且 `note=''`；`score<=3` 时 `note` 用15字内简明标出问题片段。\n\n"
        + "\n\n---\n\n".join(blocks)
    )


def build_p2_prompt(chunk: list) -> str:
    blocks = [
        f"### ITEM: {x['item']}\n[SOURCE]\n{x['source']}\n\n[REWRITE]\n{x['rewrite']}\n\n[DIFF_HINTS]\n{x['word_diff_hints']}"
        for x in chunk
    ]
    return (
        f"请按系统提示词【Pass 2 双文事实核查与编辑质量净变化准则】逐条核查以下 {len(chunk)} 条样本。"
        f"严禁调用除 `finish` 外的任何工具；自检：任一 E1..E10='Y' ⇔ FAITHFUL='N' 且 EDIT_QUALITY_DELTA='MAJOR_DEFECT'；FAITHFUL='Y' ⇔ FACT_SEVERITY='NONE'；有错或微瑕/缺陷时 evidence 用1句精准说明。\n\n"
        + "\n\n---\n\n".join(blocks)
    )


sem = asyncio.Semaphore(32)
failures = []


async def run_chunk(
    chunk: list,
    pass_tag: str,
    type_name: str,
    schema: dict,
    prompt_fn,
    val_fn,
    rater: str,
    model_name: str,
    cache_path: Path,
    audit_file: Path,
    progress_dict: dict,
    target_n: int,
    depth: int = 0,
):
    expected_ids = [x["item"] for x in chunk]
    prompt = prompt_fn(chunk)
    tag = f"{pass_tag} {rater[:6]} {expected_ids[0]}..{expected_ids[-1]}" if len(expected_ids) > 1 else f"{pass_tag} {rater[:6]} {expected_ids[0]}"
    last_err = None
    max_tries = 2 if len(chunk) > 1 else 3
    for attempt in range(max_tries):
        try:
            async with sem:
                a = agent(
                    prompt=prompt,
                    schema=schema,
                    role=tag,
                    type_name=type_name,
                    model=model_name,
                )
                res = await a
                save_audit(audit_file, rater, model_name, getattr(a, "conversation_id", None), expected_ids)
            norm = val_fn(res, expected_ids)
            save_rows(cache_path, norm)
            progress_dict[rater] += len(norm)
            if progress_dict[rater] % 160 < len(norm) or progress_dict[rater] >= target_n:
                append_log(f"[{pass_tag}] {rater}: {progress_dict[rater]}/{target_n} done")
            return len(norm)
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            append_log(f"RETRY {tag} (try {attempt+1}/{max_tries}, sz={len(chunk)}): {last_err}")
            await asyncio.sleep(2 * (attempt + 1))

    if len(chunk) > 1 and depth < 4:
        mid = len(chunk) // 2
        append_log(f"SPLIT {tag} -> {mid} + {len(chunk)-mid}")
        c1 = await run_chunk(chunk[:mid], pass_tag, type_name, schema, prompt_fn, val_fn, rater, model_name, cache_path, audit_file, progress_dict, target_n, depth + 1)
        c2 = await run_chunk(chunk[mid:], pass_tag, type_name, schema, prompt_fn, val_fn, rater, model_name, cache_path, audit_file, progress_dict, target_n, depth + 1)
        return c1 + c2

    failures.append({"pass": pass_tag, "rater": rater, "items": expected_ids, "error": last_err})
    append_log(f"FAILED {tag}: {last_err}")
    return 0


def build_pending_tasks(batches_path: Path, raters_cfg: list):
    batches = json.loads(batches_path.read_text(encoding="utf-8"))
    lists = []
    prog = {}
    for rater, model_name, cache_path in raters_cfg:
        done = load_done(cache_path)
        prog[rater] = len(done)
        tlist = []
        for b in batches:
            rem = [x for x in b if x["item"] not in done]
            if rem:
                tlist.append((rem, rater, model_name, cache_path))
        lists.append(tlist)
    interleaved = []
    for i in range(max(len(lists[0]), len(lists[1]))):
        if i < len(lists[0]):
            interleaved.append(lists[0][i])
        if i < len(lists[1]):
            interleaved.append(lists[1][i])
    return interleaved, prog


t_all = time.time()

# ---------------- PHASE 1: PASS 1 MEDIUM ----------------
phase("Pass 1 Medium Monadic Publishability (1,008 x 2, batch=16, sem=32)")
p1_tasks, p1_prog = build_pending_tasks(B1_PATH, RATERS_P1)
append_log(f"Starting Pass 1 Medium: {len(p1_tasks)} batches (pre-done: {p1_prog})")
log(f"Pass 1 Medium starting: {len(p1_tasks)} batches (pre-done: {p1_prog})")
t1 = time.time()
await parallel(
    p1_tasks,
    lambda t: run_chunk(t[0], "P1M", "v3-pass1-monadic", SCHEMA_P1, build_p1_prompt, validate_p1, t[1], t[2], t[3], AUDIT_P1, p1_prog, 1008),
)
# Auto-cleanup pass if any stragglers
p1_rem, p1_prog2 = build_pending_tasks(B1_PATH, RATERS_P1)
if p1_rem:
    append_log(f"Pass 1 cleanup retry: {len(p1_rem)} batches")
    await parallel(
        p1_rem,
        lambda t: run_chunk(t[0], "P1M", "v3-pass1-monadic", SCHEMA_P1, build_p1_prompt, validate_p1, t[1], t[2], t[3], AUDIT_P1, p1_prog2, 1008),
    )
p1_sec = round(time.time() - t1, 1)
p1a_n = len(load_done(RATERS_P1[0][2]))
p1b_n = len(load_done(RATERS_P1[1][2]))
append_log(f"Pass 1 Medium DONE in {p1_sec}s: A={p1a_n}/1008, B={p1b_n}/1008")
log(f"Pass 1 Medium DONE in {p1_sec}s: A={p1a_n}/1008, B={p1b_n}/1008")

# ---------------- PHASE 2: PASS 2 MEDIUM ----------------
phase("Pass 2 Medium Comparative Faithfulness & Edit Delta (756 x 2, batch=8, sem=32)")
p2_tasks, p2_prog = build_pending_tasks(B2_PATH, RATERS_P2)
append_log(f"Starting Pass 2 Medium: {len(p2_tasks)} batches (pre-done: {p2_prog})")
log(f"Pass 2 Medium starting: {len(p2_tasks)} batches (pre-done: {p2_prog})")
t2 = time.time()
await parallel(
    p2_tasks,
    lambda t: run_chunk(t[0], "P2M", "v3-pass2-comparative", SCHEMA_P2, build_p2_prompt, validate_p2, t[1], t[2], t[3], AUDIT_P2, p2_prog, 756),
)
# Auto-cleanup pass if any stragglers
p2_rem, p2_prog2 = build_pending_tasks(B2_PATH, RATERS_P2)
if p2_rem:
    append_log(f"Pass 2 cleanup retry: {len(p2_rem)} batches")
    await parallel(
        p2_rem,
        lambda t: run_chunk(t[0], "P2M", "v3-pass2-comparative", SCHEMA_P2, build_p2_prompt, validate_p2, t[1], t[2], t[3], AUDIT_P2, p2_prog2, 756),
    )
p2_sec = round(time.time() - t2, 1)
p2a_n = len(load_done(RATERS_P2[0][2]))
p2b_n = len(load_done(RATERS_P2[1][2]))
total_sec = round(time.time() - t_all, 1)

summary = {
    "total_sec": total_sec,
    "pass1_sec": p1_sec,
    "pass2_sec": p2_sec,
    "pass1_raterA_neon_medium": p1a_n,
    "pass1_raterB_carbon_medium": p1b_n,
    "pass2_raterA_neon_medium": p2a_n,
    "pass2_raterB_carbon_medium": p2b_n,
    "n_failures": len(failures),
    "failures": failures[:10],
}
append_log(f"ALL MEDIUM FINISHED: {json.dumps(summary, ensure_ascii=False)}")
log(f"ALL MEDIUM FINISHED in {total_sec}s: P1=({p1a_n},{p1b_n})/1008, P2=({p2a_n},{p2b_n})/756, failures={len(failures)}")
print(json.dumps(summary, ensure_ascii=False, indent=2))
