"""First nonempty phase snapshot after reset. Hand-labelled before inference."""

from pathlib import Path
import json

import cv2
import numpy as np
from check_front import SOURCE, match
from rim_proposals import RimProposals

RUN = Path("outputs/setup/stacked-bowls-separated-cups-4plus4-seed42")
OUT = Path(__file__).resolve().parent
LABELS = {
    0: [],
    42: [
        ("white", 135, 279),
        ("gray", 192, 267),
        ("orange", 246, 279),
        ("orange", 276, 298),
        ("white", 395, 279),
        ("black", 453, 267),
    ],
}


def rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def review(detector, prefix):
    images, data = [], []
    for step, targets in LABELS.items():
        image = rgb(RUN / f"{step:04d}_front.png")
        obs = list(detector.candidates(image))
        found = match(targets, obs)
        data.append(
            dict(
                step=step,
                targets=len(targets),
                hits=len(found),
                missing=[t for i, t in enumerate(targets) if i not in found],
                extra=len(obs) - len(found),
            )
        )
        for obj in obs:
            contours, _ = cv2.findContours(
                obj.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(image, contours, -1, (0, 230, 255), 1)
        for i, (_, x, y) in enumerate(targets):
            cv2.circle(
                image, (x, y), 3, (0, 255, 0) if i in found else (255, 0, 80), -1
            )
        images.append(image[195:342, 80:560])
    (OUT / f"{prefix}.json").write_text(json.dumps(data, indent=2) + "\n")
    assert cv2.imwrite(
        str(OUT / f"{prefix}.png"), cv2.cvtColor(np.vstack(images), cv2.COLOR_RGB2BGR)
    )
    return data


if __name__ == "__main__":
    print(review(RimProposals(rgb(SOURCE / "0_0_front.png")), "motion-frozen"))
