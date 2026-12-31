"""Diagnostic only. Re-detect a stable rim using a short-lived appearance reference."""

from collections import deque

import cv2
import numpy as np

from color16.tracker import Candidate


def _region(mask):
    y, x = mask.nonzero()
    return np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]


class StableAppearance:
    """Match the current RGB, never blindly reuse masks or propagate recovered hits."""

    def __init__(self, detector):
        self.detector = detector
        self.history = deque(maxlen=2)

    def candidates(self, image):
        raw = list(self.detector.candidates(image))
        final = raw.copy()
        if len(self.history) == 2:
            first, second = self.history
            for obj, previous in second:
                loc = _region(obj.mask)
                if any(a.mask[loc].any() for a in final):
                    continue
                if not any(
                    old.color == obj.color
                    and np.count_nonzero(old.mask & obj.mask) >= 0.8 * obj.mask.sum()
                    for old, _ in first
                ):
                    continue
                current = image[loc]
                local = obj.mask[loc]
                change = np.max(cv2.absdiff(current, previous), axis=2)
                same = (change <= 12) & local
                if same.sum() < 0.90 * local.sum():
                    continue
                # Require consistent gradients on a textured surface, not just a flat patch.
                a = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
                b = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
                if (
                    a.std() < 5
                    or b.std() < 5
                    or cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.85
                ):
                    continue
                mask = np.zeros(image.shape[:2], bool)
                mask[loc] = same
                final.append(Candidate(obj.color, mask))
        self.history.append([(o, image[_region(o.mask)].copy()) for o in raw])
        return final


def confirm_patch(reference, current, mask, *, min_keep=0.90):
    """Recover a stationary pre-grasp patch only with current-frame RGB support."""
    region = _region(mask)
    a, b = reference[region], current[region]
    valid = mask[region]
    delta = cv2.absdiff(a,b).max(axis=2)
    keep = valid & (delta <= 15)
    if keep.sum() < min_keep * valid.sum():
        return None
    gray_a = cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(b,cv2.COLOR_RGB2GRAY)
    if gray_a.std() < 4 or cv2.matchTemplate(gray_b,gray_a,cv2.TM_CCOEFF_NORMED)[0,0] < .85:
        return None
    result = np.zeros_like(mask)
    result[region] = keep
    return result
