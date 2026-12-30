"""Reproduce Figure 4 and the post hoc Wave 1 analysis (requires openpyxl)."""
from collections import Counter
from pathlib import Path
from random import Random

import openpyxl

WAVE = Path(__file__).resolve().parents[2] / "data/blind_eval_v3/wave1"
INPUT, DP, FULL = "unmodified_input", "inst_deepseek_prompt", "ours_full"
CASE = "MD_TEST_ECON_FIN_0020_H2L"


def records(prefix):
    path, = WAVE.glob(prefix + "*.xlsx")
    book = openpyxl.load_workbook(path, read_only=True)
    rows = book.active.values
    keys = next(rows)
    out = {}
    for values in rows:
        row = dict(zip(keys, values))
        if row["is_anchor"]:
            continue
        key = row["eval_id"], row["system"]
        assert key not in out
        out[key] = row
    book.close()
    return out


def scores(row):
    return tuple(row[f"Rater{j}_Score"] for j in "AB")


def audit():
    prose, claims = records("02_Pass1"), records("03_Pass2")
    ids = sorted(i for i, s in prose if s == INPUT)
    assert len(ids) == 240
    outcomes = {s: Counter() for s in (DP, FULL)}
    groups = {False: [], True: []}
    for i in ids:
        baseline = scores(prose[i, INPUT]) == (4, 4)
        passes = {}
        for s in (DP, FULL):
            pair = claims[i, s]
            assert pair["SOURCE"] == prose[i, INPUT]["Text"]
            assert pair["REWRITE"] == prose[i, s]["Text"]
            ready = scores(prose[i, s]) == (4, 4)
            faithful = all(pair[j + "_FAITHFUL"] == "Y" for j in "AB")
            assert faithful == pair["Both_Faithful"]
            passes[s] = ready and faithful
            c = outcomes[s]
            c["ready"] += ready
            c["joint"] += passes[s]
            c["gain"] += not baseline and passes[s]
            c["loss"] += baseline and not passes[s]
            c["faithful_loss"] += baseline and faithful and not ready
            if i == CASE:
                assert faithful and scores(prose[i, INPUT]) == (2, 2)
                assert scores(prose[i, s]) == ((4, 4) if s == DP else (2, 2))
        groups[baseline].append(int(passes[DP]) - int(passes[FULL]))
    n_ready = len(groups[True])
    for c in outcomes.values():
        assert c["joint"] == n_ready + c["gain"] - c["loss"]
    return outcomes, groups


def paired_interval(deltas, rng):
    # Each entry is the difference for one paper. Resample papers within stratum.
    n = len(deltas)
    means = sorted(100 * sum(rng.choices(deltas, k=n)) / n for _ in range(10000))
    return tuple(round(x, 1) for x in (100 * sum(deltas) / n, means[249], means[9749]))


if __name__ == "__main__":
    counts, by_input = audit()
    for s, c in counts.items():
        print(s, dict(c))
    rng = Random(20261230)
    for ready, group in by_input.items():
        print("Input ready:", ready, len(group), Counter(group),
              "DP minus Full (pp), 95% interval:", paired_interval(group, rng))
