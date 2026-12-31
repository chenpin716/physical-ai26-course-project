"""Offline visible-point diagnostic for the six fixed front-camera smoke frames.

Run with PYTHONPATH set to the course root. Only the first frame supplies
color samples. An accepted mask must contain exactly one hand-labelled point
of the right color. This checks identity at a point, not full mask quality.
"""
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from color16.source_tracker import ColorCalibration, SourceTracker

OUTPUT = Path(__file__).resolve().parent
SOURCE = Path("outputs/setup/color16-stability-01")
COLORS = dict(b="black", g="gray", o="orange", w="white")
# Hand-marked visible surfaces. Two bowls, six rear cups, two front cups.
CUPS = [(136, 280), (245, 279), (306, 279), (341, 279),
        (400, 279), (510, 279), (278, 298), (373, 298)]
LABELS = {
    "0_0": "gb oowwowow",
    "0_1": "bg oooowwww",
    "1_0": "gb oowwwwoo",
    "1_1": "bg owowwowo",
    "2_0": "-g -o----oo",
    "2_1": "g- --o-o--o",
}


def points(name):
    y = 285 if name.startswith("1_") else 236
    coords = [(192, y), (453, y)] + CUPS
    return [(COLORS[key], x, y) for key, (x, y) in
            zip(LABELS[name].replace(" ", ""), coords, strict=True) if key != "-"]


def calibrate(rgb):
    samples = {}
    for color, x, y in points("0_0"):
        samples.setdefault(color, []).append(np.median(rgb[y-2:y+3, x-2:x+3], axis=(0, 1)))
    return ColorCalibration({key: np.asarray(values, dtype=np.uint8)
                             for key, values in samples.items()})


def match(targets, observations):
    claims = []
    for obs in observations:
        hits = [i for i, (_, x, y) in enumerate(targets) if obs.mask[y, x]]
        if len(hits) == 1 and targets[hits[0]][0] == obs.color:
            claims.append(hits[0])
    return {i for i, count in Counter(claims).items() if count == 1}


def main(rim=False):
    from rim_proposals import RimProposals
    rows, tiles = [], []
    calibration = None
    report = json.loads((SOURCE / "report.json").read_text())
    for name in LABELS:
        rgb = cv2.cvtColor(cv2.imread(str(SOURCE / f"{name}_front.png")), cv2.COLOR_BGR2RGB)
        assert rgb.shape == (480, 640, 3)
        targets = points(name)
        scene, lane = map(int, name.split("_"))
        row = report[scene * 2 + lane]
        black, gray, orange, white = row["counts"]
        assert row["env"] == lane and Counter(c for c, _, _ in targets) == Counter(
            black=int(black > 0), gray=int(gray > 0), orange=orange, white=white)
        if calibration is None:
            calibration = calibrate(rgb)
            detector = RimProposals(rgb)
        if rim:
            obs = list(detector.candidates(rgb))
        else:
            roi = np.zeros(rgb.shape[:2], bool)
            roi[210:335, 95:545] = True
            tracker = SourceTracker(roi, min_area_px=400, max_area_px=3000, calibration=calibration)
            obs = list(tracker.update(rgb).values())
        matched = match(targets, obs)
        missing = [t for i, t in enumerate(targets) if i not in matched]
        rows.append(dict(frame=name, calibration=name == "0_0", targets=len(targets),
                         matched=len(matched), unmatched_masks=len(obs)-len(matched), missing=missing))
        for obj in obs:
            contours, _ = cv2.findContours(obj.mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb, contours, -1, (0, 235, 255), 1)
        for i, (_, x, y) in enumerate(targets):
            cv2.circle(rgb, (x, y), 3, (0, 255, 0) if i in matched else (255, 0, 80), -1)
        tiles.append(rgb[205:340, 80:560])
    prefix = "rim" if rim else "visible"
    (OUTPUT / f"{prefix}.json").write_text(json.dumps(rows, indent=2) + "\n")
    assert cv2.imwrite(str(OUTPUT / f"{prefix}.png"), cv2.cvtColor(np.vstack(tiles), cv2.COLOR_RGB2BGR))
    for row in rows:
        print(row["frame"], row["matched"], row["targets"], row["unmatched_masks"],
              Counter(m[0] for m in row["missing"]))


if __name__ == "__main__":
    main()
    main(rim=True)
