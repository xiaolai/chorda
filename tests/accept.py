"""python3 tests/accept.py reference.log candidate.log candidate.wasm
   python3 tests/accept.py --overlap paired.log candidate.wasm
Score the frozen #3902 WASM observation bundle, not the engine's own confidence.
"""
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

if not __debug__:
    raise SystemExit("Acceptance requires Python assertions enabled")


def read(path, digest):
    lines = Path(path).read_text().splitlines()
    hashes = [s.split()[-1] for s in lines if s.startswith(("BENCHSHA ", "BUILD "))]
    assert hashes == [digest] * 3, "wrong WASM or incomplete replay"
    rows = {tag: [json.loads(s[len(tag)+1:]) for s in lines if s.startswith(tag + " ")]
            for tag in ("QC", "BEND", "SESSION", "UNIT")}
    assert [len(r) for r in rows.values()] == [1089, 56, 72, 6], "missing/extra observations"
    rows["CAP"] = [s.split()[1:] for s in lines if s.startswith("CAP ")]
    return rows


def band(c):
    return 1 if c > 4 else -1 if c < -4 else 0


def quality(rows, key):
    errors = sorted(abs(x[key] - x["ref"]) for x in rows)
    return (statistics.median(errors), errors[math.ceil(.95 * len(rows)) - 1],
            max(errors), sum(band(x[key]) != band(x["ref"]) for x in rows))


def check(base, test):
    assert test["CAP"] == base["CAP"], "first-pass capo regression"
    for a, b in zip(base["QC"], test["QC"]):
        case = (a["sr"], a["inst"], a["id"])
        assert all(a.get(k) == b.get(k) for k in ("id", "sr", "gid", "k", "idx", "inst", "ref", "total")), case
        assert b["wrong"] == 0 and 0 <= b["dead"] < .5*b["total"], ("repeat lock", case)
        for key in ("summary", "mid"):
            if key == "summary" and a[key] is None and b[key] is None:
                continue
            assert isinstance(b[key], (int, float)) and math.isfinite(b[key]), ("missing", case)
            if "ref" in a:
                ref = a["ref"]
                assert band(ref) * band(b[key]) != -1, ("opposite", case)
                assert abs(b[key]-ref) <= abs(a[key]-ref) + .5, ("error", case, key, a[key], b[key])
    for sr, inst in sorted({(q["sr"], q["inst"]) for q in base["QC"]}):
        old, new = [[q for q in d["QC"] if (q["sr"], q["inst"]) == (sr, inst)] for d in (base, test)]
        assert sum(x["dead"] for x in new) <= sum(x["dead"] for x in old), ("coverage", sr, inst)
        for key in ("summary", "mid"):
            before, after = [quality([q for q in rows if "ref" in q], key) for rows in (old, new)]
            assert all(y <= x + 1e-6 for x, y in zip(before, after)), (sr, inst, key, before, after)
    for a, b in zip(base["BEND"], test["BEND"]):
        case = (a["key"], a["movement"])
        assert case == (b["key"], b["movement"]) and a["goal"] == b["goal"], case
        assert b["needle_pass"] and 28 >= b["early_ok"] >= max(14, a["early_ok"]), case
        assert 35 >= b["needle_ok"] >= max(18, a["needle_ok"]), case
        assert all(0 <= b[k] <= a[k] for k in ("early_reversed", "late_reversed")), ("wrong live", case)
    counts = Counter()
    for a, b in zip(base["SESSION"], test["SESSION"]):
        case = (a["inst"], a["order"], a["style"], a["turn"])
        assert all(a[k] == b[k] for k in ("inst", "order", "style", "turn", "k")), case
        assert b["cur"] == b["k"] and len(b["pt"]) == len(b["summary"]) == 6, case
        assert all(v is not None and math.isfinite(v) for v in b["summary"]), case
        ambiguous = True
        for p, q in zip(a["pt"], b["pt"]):
            ambiguous &= p["shared"]
            assert (p["i"], p["shared"]) == (q["i"], q["shared"]), case
            blocks = {k: q[k] for k in ("good", "wrong", "pending", "silent")}
            assert min(blocks.values()) >= 0 and sum(blocks.values()) == 90, case
            assert q["wrong"] <= (p["wrong"] if ambiguous else 0), ("stale target", case, q)
            assert p["good"] < 45 or q["good"] >= 45, ("lost lock", case, q)
            counts.update(blocks)
    assert counts["good"] >= sum(p["good"] for s in base["SESSION"] for p in s["pt"]), counts
    return dict(counts)


def ownership(test):
    units = {row["id"]: row["states"] for row in test["UNIT"]}
    assert units["standard"][-1]["cur"] == 0
    before, after = units["adjacent"][-2:]
    assert before["cur"] == after["cur"] == 0
    assert before["c"][1] is not None and before["c"][2] is None
    updates = [v for u, v in zip(before["c"], after["c"]) if v is not None and u != v]
    assert len(updates) <= 1, ("single tone used twice", updates)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--overlap"]:
        # #3911: E2/E4 in both orders, scored 280–680 ms after the second attack.
        log, wasm = map(Path, sys.argv[2:])
        lines = log.read_text().splitlines(keepends=True)
        sha = hashlib.sha256(wasm.read_bytes()).hexdigest()
        assert [s.split() for s in lines if s.startswith("BUILD ")] == [
            ["BUILD", "baseline", "f22fcb0d5c5a9b28bc3d5f537d8cbcf18f3cf94ebd3b74aaa9dca8bea3219709"],
            ["BUILD", "candidate", sha]]
        rows = [s for s in lines if s.startswith("MIX ")]
        assert len(rows) == 192
        assert hashlib.sha256("".join(rows[:96]).encode()).hexdigest() == "5b9d49303766daf13d8423e5adfedc468445a5b016226d33b51438c0cf1395ed"
        losses = []
        for old, new in zip(rows[:96], rows[96:]):
            a, b = json.loads(old[4:]), json.loads(new[4:])
            case = (a["id"], a["second"], a["spacing"], a["db"])
            assert b["name"] == "candidate" and b["before"] == 0, case
            assert case == (b["id"], b["second"], b["spacing"], b["db"]), case
            blocks = (b["good"], b["bad"], b["unknown"])
            assert all(type(n) is int and n >= 0 for n in blocks) and sum(blocks) == 150, case
            if b["good"] < a["good"] or b["bad"] > a["bad"]:
                losses.append((case, (a["good"], a["bad"]), blocks[:2]))
        assert not losses, ("overlap losses (good, bad)", losses)
        print("OVERLAP PASS", sha, "96 pairs")
        sys.exit(0)
    ref, candidate, wasm = map(Path, sys.argv[1:])
    assert hashlib.sha256(ref.read_bytes()).hexdigest() == "50d07327918376dcf7fed499793844a0c7c4130064c7c505dad35f07ab690aad"
    baseline = read(ref, "f22fcb0d5c5a9b28bc3d5f537d8cbcf18f3cf94ebd3b74aaa9dca8bea3219709")
    sha = hashlib.sha256(wasm.read_bytes()).hexdigest()
    actual = read(candidate, sha)
    print("HISTORY PASS", sha, check(baseline, actual))
    ownership(actual)
    print("SINGLE-PLUCK PASS")
