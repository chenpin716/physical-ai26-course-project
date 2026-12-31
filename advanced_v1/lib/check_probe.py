"""Offline candidate screening. A probe contains phase samples, never training frames."""

import json
import math
from pathlib import Path
import sys

from color16.controller import Episode, Item, KINDS
from color16.layout import L, SLOTS
from color16.time_budget import BASE_SECONDS, FPS, episode_seconds


def check(header, transitions, report):
    def need(ok, why):
        if not ok:
            raise ValueError(why)

    need(header["official"] is False, "wrong run type")
    counts = header["counts"]
    need(
        len(counts) == 4
        and all(type(n) is int and 0 <= n <= 4 for n in counts)
        and sum(counts),
        "counts",
    )
    names = [f"{c}_{k}" for c, n in zip(KINDS, counts) for k in range(n)]
    need(set(header["source"]) == set(names), "source")
    items = []
    for uid in names:
        color = uid.split("_")[0]
        x, y, z, _ = header["source"][uid]
        level = (
            round((z - L.TABLE_Z) / L.BOWL_STACK_STEP) if KINDS[color] == "bowl" else 0
        )
        need(math.isclose(z, L.TABLE_Z + level * L.BOWL_STACK_STEP), "source level")
        items.append(Item(uid, color, x, y, level))
    state = Episode(
        items,
        outer_white_first=header.get("outer_white_first", False),
        space_white_pair=header.get("space_white_pair", False),
        white_rightward=header.get("white_rightward", False),
        full_row_outward=header.get("full_row_outward", False),
        orange_row_outward=header.get("orange_row_outward", False),
        travel_weight=header.get("travel_weight", 0.0),
    )
    need(header["order"] == [i.uid for i in state.queue], "order")
    need(
        report["expert_done"] is True
        and report["failure_phase"] == -1
        and report["retry"] is False,
        "abort or retry",
    )
    need(len(transitions) == len(names) * 8, "missing phase or retry")
    # Older traces had a fixed 90 s horizon. Do not extend them retroactively.
    seconds = BASE_SECONDS
    if "episode_length_s" in header or "episode_length_s" in report:
        seconds = episode_seconds(counts)
        need(
            header.get("episode_length_s") == report.get("episode_length_s") == seconds,
            "inconsistent time limit",
        )
    need(
        type(report["steps"]) is int and 0 < report["steps"] <= seconds * FPS,
        "time budget",
    )
    exceeded = report["steps"] > BASE_SECONDS * FPS
    need(report.get("exceeded_90s", exceeded) is exceeded, "inconsistent elapsed time")
    need(0 <= report["max_finished_cup_drift_m"] <= 0.008, "finished cup displaced")

    def poses(p):
        need(
            set(p) == set(names)
            and all(len(v) == 3 and all(map(math.isfinite, v)) for v in p.values()),
            "missing or invalid pose",
        )
        return p

    initial = poses(header["initial"])
    final = poses(report["final"])
    # Reuse the speed and upright diagnostics from the unmodified multi-object evaluator.
    for obj in items:
        metrics = report["stability"][obj.uid]
        limit = 0.25 if obj.kind == "bowl" else 0.05
        need(
            0.92 < metrics["up"] <= 1 and 0 <= metrics["speed_m_s"] < limit,
            "unstable placement",
        )
    cups = [final[o.uid][:2] for o in items if o.kind == "cup"]
    need(
        all(math.dist(a, b) >= 0.088 for j, a in enumerate(cups) for b in cups[:j]),
        "cup separation",
    )
    labels = []
    previous = -1
    for n, r in enumerate(transitions):
        i, phase = divmod(n, 8)
        t = r["step"]
        need(
            type(t) is int and previous < t < report["steps"] and (n or t == 0),
            "invalid time",
        )
        previous = t
        need((r["index"], r["phase"]) == (i, phase), "out of sequence")
        p = poses(r["poses"])
        uid = header["order"][i]
        if phase == 4:
            need(p[uid][2] - initial[uid][2] >= 0.04, "target not lifted")
            state.confirm_pick(uid)
        cue = state.cue()
        need(
            (r["uid"], r["text"], r["target"]) == (cue.uid, cue.text, cue.target),
            "incorrect cue",
        )
        if phase in (0, 4):
            labels.append(dict(start=t, uid=uid, target=cue.target, text=cue.text))
        if phase == 7:
            # Existing V2 release tolerance and nesting window, used as diagnostic flags only.
            dest = final[cue.target][:2] if cue.level else SLOTS[cue.slot]
            need(math.dist(final[uid][:2], dest) < 0.013, "off target")
            z = L.BASKET_FLOOR_Z + cue.level * L.BOWL_STACK_STEP
            need(abs(final[uid][2] - z) < 0.015, "wrong layer")
            state.confirm_place(uid, cue.slot, cue.level, stable=True)
    for i, r in enumerate(labels):
        r["stop"] = labels[i + 1]["start"] if i + 1 < len(labels) else report["steps"]
    return dict(
        official=False,
        training_ready=False,
        episode_length_s=seconds,
        elapsed_s=report["steps"] / FPS,
        exceeded_90s=exceeded,
        intervals=labels,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = check(
        json.loads((root / "initial.json").read_text()),
        [json.loads(x) for x in (root / "transitions.jsonl").read_text().splitlines()],
        json.loads((root / "diagnostic.json").read_text()),
    )
    print(json.dumps(result, indent=2))
