"""Decide from sealed receipts which of the overlapping layouts still need a new demonstration."""

from pathlib import Path
import json
import subprocess
from convert import HERE, PANEL, read, reference
from pick64 import batch_rows, EXTRA, decisions
from compliance63 import reconcile
from motion_audit64 import report
from learning46 import sha

BASE = Path("/mnt/data2tb")
RESERVE = HERE.parent / "reserve65"
FIRST = BASE / "adv45-v1-refresh36-r1"
SECOND = BASE / "adv45-v1-reserve41-r1"
THIRD = BASE / "adv45-v1-overlap-r1"
PLAN = BASE / "adv45-v1-overlap-r1-plan.json"


def eligible(row, score):
    return (
        row["frames"] == score["frames"]
        and not score["outside"]
        and not score["ik_failed"]
        and score["edge_raw"] == score["edges"] == 2 * sum(row["task"]["counts"])
    )


def requirements(original):
    issues, reserved = reconcile(original)
    audit = read(HERE / "motion64.json")
    if len(audit) != len(original):
        raise ValueError("missing motion audit")
    for i, x in enumerate(audit, 1):
        if not eligible(original[i], x):
            issues.setdefault(i, []).append("joint range, IK or grip transition")
    return issues, reserved


def approved(root, panel, original):
    new = batch_rows(root, panel, original)
    for i, row in new.items():
        if not row:
            continue
        p = Path(row["path"])
        if (
            sha(p / "actions.npz")
            != read(p / "collection.json")["files"]["actions.npz"]
        ):
            raise ValueError("unverified actions")
        score = report(row)
        if not eligible(row, score):
            print("excluded motion", i, score, flush=True)
            new[i] = None
    return new


def verify():
    for manifest in (
        PANEL.parent / "evidence.sha256",
        PANEL.parent / "trace.sha256",
        PANEL.parent / "extra.sha256",
        RESERVE / "trace.sha256",
        HERE / "convert.sha256",
    ):
        subprocess.run(["sha256sum", "--quiet", "-c", str(manifest)], check=True)


def overlap(original, issues, reserved):
    first = approved(FIRST, PANEL, original)
    extra = approved(EXTRA, PANEL.parent / "extra.json", original)
    if set(first) != reserved or set(extra) != {24}:
        raise ValueError("wrong original panel")
    first.update(extra)
    panel = [
        dict(task=original[i]["task"])
        for i in sorted(first)
        if i in issues and first[i] is None
    ]
    return first, panel


def refresh(root, prefer, quality):
    if root != FIRST:
        raise ValueError("unexpected source")
    verify()
    original = reference()
    issues, reserved = requirements(original)
    new, panel = overlap(original, issues, reserved)
    if read(PLAN) != panel:
        raise ValueError("changed overlap")
    second = approved(SECOND, RESERVE / "panel.json", original)
    if set(second) != set(issues) - set(new):
        raise ValueError("missing reserved teacher")
    new.update(second)
    if panel:
        new.update(approved(THIRD, PLAN, original))
    invalid = sorted(i for i in issues if not new.get(i))
    if invalid:
        raise ValueError(f"required new demonstrations missing {invalid}")
    return decisions(original, new, issues, prefer, quality)


if __name__ == "__main__":
    verify()
    original = reference()
    issues, reserved = requirements(original)
    first, panel = overlap(original, issues, reserved)
    print("additional layouts", [x["task"]["index"] for x in panel], flush=True)
    with PLAN.open("x") as f:
        json.dump(panel, f, indent=2)
