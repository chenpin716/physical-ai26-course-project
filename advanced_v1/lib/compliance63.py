"""Reconcile replay and RGB audit with the previously selected disturbance panel."""

import json
from pathlib import Path
from hashlib import sha256

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def reconcile(source):
    dp = read(HERE / "dp.json")
    tags = read(HERE / "guides.json")
    panel = read(HERE / "panel.json")
    keys = list(range(1, 201))
    if (
        any([r["index"] for r in rows] != keys for rows in (dp, tags))
        or sorted(source) != keys
    ):
        raise ValueError("missing original V1 layout")
    issues = {}
    for r, t in zip(dp, tags, strict=True):
        i = r["index"]
        failures = []
        if (
            r.get("error")
            or r["mismatches"]
            or r["reconstructed"] != sum(source[i]["task"]["counts"])
        ):
            failures.append("DP replay")
        if (
            t["bad"]
            or sum(t["counts"].values()) != source[i]["frames"]
            or r.get("changed")
        ):
            failures.append("grasp or guide")
        if failures:
            issues[i] = failures
    reserved = {r["task"]["index"] for r in panel}
    if len(reserved) != 36 or any(
        r["task"] != source[r["task"]["index"]]["task"] for r in panel
    ):
        raise ValueError("refresh coverage")
    return issues, reserved


if __name__ == "__main__":
    from pool63 import SOURCE

    rows = {r["task"]["index"]: r for r in read(SOURCE)["rows"]}
    issues, reserved = reconcile(rows)
    extra = sorted(set(issues) - reserved)
    print("required", issues, "extra", extra, "optional", len(reserved - set(issues)))
    (HERE / "extra.json").write_text(
        json.dumps([dict(task=rows[i]["task"]) for i in extra], indent=2)
    )
    files = [SOURCE] + [
        HERE / f
        for f in (
            "dp.json",
            "guides.json",
            "audit63.py",
            "guides63.py",
            "compliance63.py",
            "panel.json",
            "extra.json",
        )
    ]
    (HERE / "evidence.sha256").write_text(
        "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in files)
    )
