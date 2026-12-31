"""Only approved table replacements may enter the full V1 release."""

from pathlib import Path
import sys

from convert import HERE, read
from learning46 import sha

sys.path.append(str(HERE.parent / "reuse63"))
from guides63 import check

EXTRA = Path("/mnt/data2tb/adv45-v1-refresh24extra-r1")


def decisions(original, replacements, issues, prefer, quality):
    missing = set(issues) - set(replacements)
    if missing:
        raise ValueError(f"missing required replacement {sorted(missing)}")
    chosen = {}
    comparison = {}
    for i, new in sorted(replacements.items()):
        old = original[i]
        before = quality(old)
        after = quality(new) if new else None
        valid = after and not after["changes"] and after["worst_mask"] >= 0.35
        if i in issues and not valid:
            raise ValueError(
                f"replacement required for {i}, never fall back to excluded original"
            )
        use = bool(valid and (i in issues or prefer(before, after)))
        chosen[i] = new if use else old
        comparison[i] = dict(
            before=before, after=after, replaced=use, issues=issues.get(i, [])
        )
    return chosen, comparison


def batch_rows(root, panel, original):
    batch = read(root / "batch.json")
    reserved = {x["task"]["index"] for x in read(panel)}
    accepted = {x["task"]["index"]: x for x in batch["receipts"]}
    rejected = {int(x) for x in batch["rejected"]}
    if (
        not batch["teacher_only"]
        or len(reserved) != batch["attempted"]
        or len(accepted) != batch["accepted"]
        or len(accepted) != len(batch["receipts"])
        or set(accepted) & rejected
        or set(accepted) | rejected != reserved
    ):
        raise ValueError("invalid refresh coverage")
    rows = dict.fromkeys(reserved)
    for i, receipt in accepted.items():
        old = original[i]
        p = root / f"episode-{i:03}"
        proof = receipt["proof"]
        if (
            receipt != read(p / "accepted.json")
            or proof != read(p / "proof.json")
            or proof["path"] != str(p)
            or receipt["task"] != old["task"]
            or proof["collection_sha"] != sha(p / "collection.json")
            or proof["items"] != sum(old["task"]["counts"])
        ):
            raise ValueError("untrusted refresh")
        new = dict(
            task=old["task"],
            path=str(p),
            frames=proof["frames"],
            collection_sha=proof["collection_sha"],
        )
        tags = check(new)
        if not tags["bad"] and sum(tags["counts"].values()) == new["frames"]:
            rows[i] = new
        else:
            print("excluded prompt mismatch", i, tags["bad"], flush=True)
    return rows
