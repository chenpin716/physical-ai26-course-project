"""Generate targeted 56-episode dense + hard-zone Color16 V1 supplement quota.

Targets the exact remaining failure modes observed in 30K EMA closed-loop eval:
  - 24 x 16-obj full dense scenes (mixed 4-high bowl stacks + 8 cups)
  - 16 x 12-obj dense scenes (8x 3-each, 4x 4-bowls/2-cups, 4x 2-bowls/4-cups)
  - 16 x hard-zone 3..8-obj scenes (near-green-basket x in [6.76, 6.96], y <= 2.94 or far-right x <= 6.64)
Exact 4-color symmetry: [163, 163, 163, 163] (652 total objects), travel_weight=0.22.
"""
from __future__ import annotations
import os

import json
from collections import Counter
from pathlib import Path

from color16.demonstration import compile_scene
from color16.layout import column_options, sample

OUT_PATH = Path(os.environ.get("COLOR16_COLLECT_DIR", str(Path(__file__).resolve().parent))) / "collection_quota_v3_dense56.json"


def _has_hard_zone(scene) -> bool:
    for _, x, y in scene.rows:
        if (6.76 <= x <= 6.96 and y <= 2.945) or (x <= 6.64):
            return True
    return False


def _select_columns(options, ep_idx: int, desired_k_counter: Counter):
    by_k: dict[int, list] = {}
    for opt in options:
        k = len(opt)
        if k <= 4:
            by_k.setdefault(k, []).append(opt)
    if not by_k:
        return options[ep_idx % len(options)]
    ks = sorted(by_k.keys(), key=lambda k: (desired_k_counter[k], k))
    pool = by_k[ks[0]]
    mixed = [opt for opt in pool if any(len(set(col)) > 1 for col in opt)]
    cands = mixed if mixed else pool
    return cands[ep_idx % len(cands)]


def build_dense56_quota() -> dict:
    # (counts, require_hard_zone, tag)
    specs: list[tuple[tuple[int, int, int, int], bool, str]] = []
    # Group A: 24 x 16-obj dense
    for _ in range(24):
        specs.append(((4, 4, 4, 4), False, "dense16"))
    # Group B: 16 x 12-obj dense (4-color balanced)
    for _ in range(8):
        specs.append(((3, 3, 3, 3), False, "dense12_3each"))
    for _ in range(4):
        specs.append(((4, 4, 2, 2), False, "dense12_8b4c"))
    for _ in range(4):
        specs.append(((2, 2, 4, 4), False, "dense12_4b8c"))
    # Group C: 16 x hard-zone 3..8-obj (4-color balanced)
    for counts in (
        (4, 0, 0, 0),
        (0, 4, 0, 0),
        (0, 0, 4, 0),
        (0, 0, 0, 4),
        (3, 0, 0, 0),
        (0, 3, 0, 0),
        (0, 0, 3, 0),
        (0, 0, 0, 3),
        (2, 2, 2, 2),
        (2, 2, 2, 2),
        (2, 2, 2, 2),
        (2, 2, 2, 2),
        (2, 0, 2, 0),
        (0, 2, 0, 2),
        (2, 0, 0, 2),
        (0, 2, 2, 0),
    ):
        specs.append((counts, True, "hard_zone"))

    rows = []
    seen = set()
    actions = Counter()
    k_counter = Counter()
    tag_counter = Counter()

    for idx, (counts, need_hard, tag) in enumerate(specs):
        options = column_options(*counts)
        columns = _select_columns(options, idx, k_counter)
        chosen_seed = None
        chosen_scene = None
        for attempt in range(400):
            seed = 60000 + idx * 500 + attempt
            scene = sample(*counts, seed=seed, stacks={"columns": columns})
            if not scene.valid():
                continue
            if need_hard and not _has_hard_zone(scene):
                continue
            key = tuple(sorted(scene.poses().items()))
            if key in seen:
                continue
            chosen_seed = seed
            chosen_scene = scene
            seen.add(key)
            break
        if chosen_scene is None or chosen_seed is None:
            raise RuntimeError(f"Failed to sample scene for idx={idx} counts={counts} need_hard={need_hard}")
        plan = compile_scene(
            chosen_scene,
            outer_white_first=True,
            white_rightward=True,
            orange_row_outward=True,
            travel_weight=0.22,
        )
        assert len(plan) == sum(counts)
        actions.update(c.text for t in plan for c in (t.pick, t.place))
        k_counter[len(columns)] += 1
        tag_counter[tag] += 1
        rows.append(
            dict(
                index=idx,
                tag=tag,
                counts=list(counts),
                seed=chosen_seed,
                columns=[list(c) for c in columns],
            )
        )

    totals = [sum(col) for col in zip(*(r["counts"] for r in rows))]
    assert totals == [163] * 4 and len(rows) == 56, (totals, len(rows))
    return dict(
        status="ready_for_collection",
        basket_profile="farther",
        travel_weight=0.22,
        colors=["black", "gray", "orange", "white"],
        counts=totals,
        tag_distribution=dict(tag_counter),
        stack_distribution=dict(sorted(k_counter.items())),
        actions=dict(actions),
        episodes=rows,
    )


if __name__ == "__main__":
    data = build_dense56_quota()
    OUT_PATH.write_text(json.dumps(data, indent=2) + "\n")
    mixed_ep = sum(any(len(set(c)) > 1 for c in e["columns"]) for e in data["episodes"])
    print(f"Wrote {OUT_PATH} ({len(data['episodes'])} episodes)")
    print("  colors:", data["counts"])
    print("  tags:", data["tag_distribution"])
    print("  stacks:", data["stack_distribution"], "mixed:", mixed_ep)
    print("  actions:", data["actions"])
