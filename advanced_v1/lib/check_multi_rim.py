"""Audit the extended template bank on calibration and other known development views."""

import json
import cv2
import numpy as np
from check_front import SOURCE, LABELS, points, match
from check_motion import RUN, OUT, rgb, review
from multi_rim import MultiHeightRims


def calibrated(detector_class=MultiHeightRims):
    return detector_class(
        rgb(SOURCE / "0_0_front.png"),
        rgb(SOURCE / "1_0_front.png"),
        rgb(RUN / "0042_front.png"),
    )


if __name__ == "__main__":
    detector = calibrated()
    print(review(detector, "motion-calibrated"))
    rows, tiles = [], []
    for name in LABELS:
        image = rgb(SOURCE / f"{name}_front.png")
        obs = list(detector.candidates(image))
        targets = points(name)
        hits = match(targets, obs)
        missing = [t for i, t in enumerate(targets) if i not in hits]
        rows.append(
            dict(
                frame=name,
                calibration=name in {"0_0", "1_0"},
                targets=len(targets),
                hits=len(hits),
                missing=missing,
                extra=len(obs) - len(hits),
            )
        )
        for obj in obs:
            contours, _ = cv2.findContours(
                obj.mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(image, contours, -1, (0, 245, 255), 1)
        for i, (_, x, y) in enumerate(targets):
            cv2.circle(image, (x, y), 3, (0, 255, 0) if i in hits else (255, 0, 80), -1)
        tiles.append(image[205:340, 80:560])
    print([(r["frame"], r["hits"], r["extra"]) for r in rows])
    (OUT / "multi-rim.json").write_text(json.dumps(rows, indent=2) + "\n")
    assert cv2.imwrite(
        str(OUT / "multi-rim.png"), cv2.cvtColor(np.vstack(tiles), cv2.COLOR_RGB2BGR)
    )
