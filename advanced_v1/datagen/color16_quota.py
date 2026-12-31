"""Stratified 160-episode Color16 V1 quota with 1-4 mixed-color bowl stacks and random 2D/intermixed placement."""
from __future__ import annotations
import os

import json
from collections import Counter
from pathlib import Path

from color16.demonstration import compile_scene
from color16.layout import column_options, sample

# Exact 4-color symmetry across shifts (total = 160 episodes, 304 items per color).
GROUPS = {
    1: [(1, 0, 0, 0)] * 8,
    4: [(1, 1, 1, 1)] * 3 + [(2, 0, 2, 0), (2, 1, 1, 0), (3, 0, 1, 0), (4, 0, 0, 0), (2, 2, 0, 0)],
    8: [(2, 2, 2, 2)] * 6 + [(3, 1, 3, 1), (4, 0, 2, 2), (3, 2, 2, 1), (4, 1, 2, 1), (4, 0, 4, 0), (3, 3, 1, 1)],
    12: [(3, 3, 3, 3)] * 3 + [(4, 2, 4, 2), (4, 4, 2, 2), (4, 3, 3, 2)],
    16: [(4, 4, 4, 4)] * 6,
}


def _select_columns(options, episode_idx, desired_k_counter):
    """Stratify bowl stack counts across 1..4, strongly preferring mixed-color stacks when available."""
    by_k: dict[int, list] = {}
    for opt in options:
        k = len(opt)
        if k <= 4:
            by_k.setdefault(k, []).append(opt)
    if not by_k:
        return options[episode_idx % len(options)]
    # Pick the available k in 1..4 (or 0 if no bowls) with the fewest episodes so far.
    ks = sorted(by_k.keys(), key=lambda k: (desired_k_counter[k], k))
    chosen_k = ks[0]
    pool = by_k[chosen_k]
    mixed = [opt for opt in pool if any(len(set(col)) > 1 for col in opt)]
    candidates = mixed if mixed else pool
    return candidates[episode_idx % len(candidates)]


def build_quota() -> dict:
    rows = []
    seen = set()
    actions = Counter()
    k_counter = Counter()
    for size, patterns in GROUPS.items():
        for pattern in patterns:
            for shift in range(4):
                counts = pattern[shift:] + pattern[:shift]
                assert sum(counts) == size
                options = column_options(*counts)
                columns = _select_columns(options, len(rows), k_counter)
                for attempt in range(100):
                    seed = 20000 + len(rows) * 100 + attempt
                    scene = sample(*counts, seed=seed, stacks={"columns": columns})
                    key = tuple(sorted(scene.poses().items()))
                    if key not in seen:
                        break
                else:
                    raise ValueError(f"failed to find unique scene for {counts}")
                seen.add(key)
                plan = compile_scene(
                    scene,
                    outer_white_first=True,
                    white_rightward=True,
                    orange_row_outward=True,
                )
                assert scene.valid() and len(plan) == size
                actions.update(c.text for t in plan for c in (t.pick, t.place))
                k_counter[len(columns)] += 1
                rows.append(dict(index=len(rows), counts=list(counts), seed=seed, columns=[list(c) for c in columns]))

    totals = [sum(col) for col in zip(*(r["counts"] for r in rows))]
    assert totals == [304] * 4 and len(rows) == 160
    return dict(
        status="ready_for_collection",
        basket_profile="farther",
        colors=["black", "gray", "orange", "white"],
        counts=totals,
        stack_distribution=dict(sorted(k_counter.items())),
        actions=dict(actions),
        episodes=rows,
    )


if __name__ == "__main__":
    out_path = Path(os.environ.get("COLOR16_COLLECT_DIR", str(Path(__file__).resolve().parent))) / "collection_quota_v2_rand160.json"
    data = build_quota()
    out_path.write_text(json.dumps(data, indent=2) + "\n")
    mixed_ep = sum(any(len(set(c)) > 1 for c in e["columns"]) for e in data["episodes"])
    print(f"Wrote {out_path} ({len(data['episodes'])} episodes)")
    print("  colors:", data["counts"])
    print("  stack_distribution (#stacks: episodes):", data["stack_distribution"])
    print("  episodes with mixed-color stacks:", mixed_ep)
    print("  actions:", data["actions"])
