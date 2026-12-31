"""Offline, independent gates for a closed raw episode; cannot publish data."""
import json
from pathlib import Path

from audit_raw import audit
from check_probe import check
from check_bowl_sort import inspect


def review(root):
    header, diagnostic = [
        json.loads((root / name).read_text()) for name in ("initial.json", "diagnostic.json")
    ]
    rows = [json.loads(s) for s in (root / "transitions.jsonl").read_text().splitlines()]
    result = dict(run=root.name, training_ready=False,
                  bowls=inspect(header, rows, diagnostic["final"]))
    for key, verify in (("motion", lambda: check(header, rows, diagnostic)),
                        ("capture", lambda: audit(root))):
        try:
            result[key] = verify()
        except (ValueError, FileNotFoundError, KeyError) as exc:
            result[key] = dict(error=str(exc))
    result["ready_for_masks"] = not result["bowls"]["issues"] and all(
        "error" not in result[k] for k in ("motion", "capture")
    )
    return result


if __name__ == "__main__":
    import sys
    for folder in sys.argv[1:]:
        result = review(Path(folder))
        Path(__file__).with_name(result["run"] + ".pilot.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(result["run"], result["motion"].get("error", "motion OK"),
              result["capture"], result["bowls"]["issues"])
