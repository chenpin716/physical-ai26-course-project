"""CPU validation of the paired 1-env observation traces and official scores."""
import json
from pathlib import Path
import sys


def verify(root, step, count, panel="panels/multi20_panel_a.json"):
    prefix = Path(__file__).resolve().parent
    cases = json.loads((prefix/panel).read_text())
    src = "smoke_profile.json" if count == 2 else "summary.json"
    data = json.loads((root/src).read_text())
    assert len(data["trials"]) == count == data["profile"]["n_tables"]
    if count == 20:
        assert data["suite"] == "multi20" and data["mode"] == "joint-dualmask"
        assert data["totals"]["total_objects"] == 168
        assert Path(data["checkpoint"]).parent.name == step
    frames = 0
    for i, trial in enumerate(data["trials"],1):
        d = root/f"trial-{i:02}"
        score = json.loads((root/f"score-{i:02}.json").read_text())
        result = json.loads((d/"result.json").read_text())
        assert score["case"] == cases[i-1] and score["frames"] == result["frames"] == result["actions"]+60
        if count == 20:
            assert result["transfers"] == trial["transfers"] and trial["trial"] == i
            for k,s in [("qualified","completed_objects"),("wrong_basket","wrong_basket"),("full_success","full_success")]:
                assert trial[k] == score["score"][s]
        obs = d/"observations"
        assert (d/"last.png").stat().st_size and (obs/"initial.png").stat().st_size
        rows = result["transfers"]
        ticks = [0] * len(rows)
        with (d/"trace.jsonl").open() as f:
            for line in f:
                x = json.loads(line)
                idx = x["transfer"]-1
                assert 0 <= idx < len(rows)
                assert x["t"] == rows[idx]["start"] + ticks[idx]
                assert x["t"] == x["mask_tick"] + x["chunk_index"]
                assert len(x["raw"]) == len(x["sent"]) == 8 and len(x["q"]) == len(x["next_q"]) == 9
                assert x["sent"][7] == {"close":-1,"open":1}.get(x["gate"],x["grip_before"])
                ticks[idx] += 1
                frames += 1
        for j,r in enumerate(rows,1):
            meta = r["diagnostics"]
            assert meta["policy_ticks"] == ticks[j-1]
            assert meta["destination_level"] == r["level"] and "source_level" in meta["target"]
            assert meta["end_tick"] == r["start"] + ticks[j-1]
            for label in ["start","end",*meta["frames"]]:
                assert (obs/f"{j:02}-{label}.png").stat().st_size
            if r["verified"]:
                assert meta["end"] == "withdrawn" and "after" in meta
    assert frames > 0
    print(root.name, count, "matched tables",frames,"policy steps")


if __name__ == "__main__":
    verify(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),*sys.argv[4:])
