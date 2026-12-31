"""Pool official scores of several multi20 runs of one model: pool_runs.py RUN_DIR... (never mix models or tables)."""
import json, random, sys
from collections import defaultdict
from pathlib import Path

rows, seen = [], set()
for d in map(Path, sys.argv[1:]):
    for f in sorted(d.glob("score-*.json")):
        x = json.loads(f.read_text())
        case, s = x["case"], x["score"]
        key = json.dumps(case, sort_keys=True)
        assert key not in seen, f"same table twice: {f}"
        seen.add(key)
        rows.append((len(s["per_object"]), s["completed_objects"], bool(s["full_success"]), s["wrong_basket"]))


def line(name, r):
    n, k, full = sum(x[0] for x in r), sum(x[1] for x in r), sum(x[2] for x in r)
    print(f"{name}: placed {k}/{n} = {100 * k / n:.1f}%  full {full}/{len(r)} = {100 * full / len(r):.0f}%  wrong basket {sum(x[3] for x in r)}")


line("all", rows)
by = defaultdict(list)
for r in rows:
    by[r[0]].append(r)
for n in sorted(by):
    line(f"{n:>3} objects", by[n])
rng = random.Random(0)  # resample whole tables of each size: objects on one table are not independent
boot = [[r for g in by.values() for r in rng.choices(g, k=len(g))] for _ in range(4000)]
for name, stat in (("placed", lambda b: sum(x[1] for x in b) / sum(x[0] for x in b)), ("full", lambda b: sum(x[2] for x in b) / len(b))):
    v = sorted(map(stat, boot))
    print(f"95% range {name}: {100 * v[100]:.1f}-{100 * v[3899]:.1f}%")
