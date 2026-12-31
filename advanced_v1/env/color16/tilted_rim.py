"""Recover tilted gray bowl rims from a clean front view after stack disturbance."""
import cv2
import numpy as np

from color16.tracker import Candidate


def tilted_gray(image, anchors):
    # A previous track limits the search, but contributes no pixels to the new mask.
    if not anchors:
        return
    _, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    gray = ((sat < 55) & (val > 65) & (val < 172)).astype(np.uint8)
    clean = cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        # Require a bowl-width body reaching the table, or a visible black bowl underneath.
        if not (53 <= w <= 68 and 24 <= h <= 95 and area >= .70*w*h and 220 <= y <= 284):
            continue
        u = x + w // 2
        if not any(abs(u-a) <= 18 and -16 <= y+10-b <= 29 for a, b in anchors):
            continue
        if y+h < 296:
            base = val[y+h:y+h+12, u-16:u+17]
            if (base < 75).mean() < .85:
                continue
        body = labels[y:y+h, x:x+w] == i
        # Fit the central rim edge, avoiding the curved corners and noisy side walls.
        cols = np.arange(-19, 20)
        top = body[:, cols+w//2].argmax(axis=0)
        slope, intercept = np.polyfit(cols, top, 1)
        if not .135 <= abs(slope) <= .50 or np.std(top - slope*cols) > 2:
            continue
        rows, cols = np.indices(body.shape)
        depth = rows - intercept - slope * (cols-w//2)
        patch = body & (abs(cols-w//2) <= 20) & (depth >= 4) & (depth < 16)
        if patch.sum() < 440 or np.median(val[y:y+h, x:x+w][patch]) < 105:
            continue
        mask = np.zeros(image.shape[:2], bool)
        mask[y:y+h, x:x+w] = patch
        yield Candidate("gray", mask)
