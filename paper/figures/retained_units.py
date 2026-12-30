"""Recompute Figure 2 and Tables 1/A15 from the frozen 240-draft outputs.

Count complete source units kept verbatim, in order, for these three runs.
The archived fallback counters can omit units restored during paragraph repair.
"""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
RUNS = {
    "Full": "md_ours_three_tier",
    "Stage 1+3": "md_stage1_plus_stage3",
    "MaxH": "md_ours_argmax_h",
}


def recount():
    cache = json.loads((DATA / "caches/three_tier/md_t12_survivors.json").read_text())
    for name, stem in RUNS.items():
        path = DATA / "results/three_tier/generations" / (stem + ".jsonl")
        total = retained = affected = 0
        with path.open() as rows:
            for (start, stop), row in zip(cache["spans"], map(json.loads, rows), strict=True):
                units = cache["flat_segs"][start:stop]
                source, output = row["input_text"], row["output_text"]
                if " ".join(units) != " ".join(source.split()):
                    raise ValueError(f"Source mismatch for {row['eval_id']}")
                # Refuse ambiguous or out-of-order matches in a different dataset.
                cursor = count = 0
                for unit in units:
                    if unit not in output:
                        continue
                    if output.count(unit) != 1 or output.index(unit) < cursor:
                        raise ValueError(f"Check alignment for {row['eval_id']}")
                    cursor = output.index(unit) + len(unit)
                    count += 1
                logged = row["meta"]["n_fallback_segments"]
                if count != logged:
                    print(f"{name} {row['eval_id']}: logged {logged}, retained {count}")
                total += len(units)
                retained += count
                affected += count > 0
        print(f"{name}: {retained}/{total} ({retained / total:.1%}), {affected} drafts")


if __name__ == "__main__":
    recount()
