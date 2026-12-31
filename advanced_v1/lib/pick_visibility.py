"""Causal RGB verification of a stationary pick. Reset on every new pick."""
import numpy as np
from temporal import confirm_patch


class PickVisibility:
    def __init__(self, detector, color, rgb, mask):
        self.detector = detector
        self.color = color
        self.anchor = mask.copy()
        self.references = [(rgb.copy(), self.anchor)]

    def current(self, rgb, elapsed):
        if elapsed <= 0:
            raise ValueError("expected positive pick age")
        for image, mask in self.references:
            visible = confirm_patch(image, rgb, mask, min_keep=.82)
            if visible is not None:
                return visible
        if elapsed >= 55:
            return None
        # A fresh detection is required on every uncertain frame, regardless of parity.
        matches = []
        for obj in self.detector.candidates(rgb):
            if obj.color != self.color:
                continue
            overlap = np.count_nonzero(obj.mask & self.anchor)
            if overlap >= .50 * max(int(obj.mask.sum()), int(self.anchor.sum())):
                matches.append(obj.mask)
        if len(matches) != 1:
            return None
        current = matches[0]
        # The first post-reset image can differ in exposure. Cache at most one
        # independently detected early reference, never propagate a recovered patch.
        if elapsed <= 3 and len(self.references) == 1:
            shared = current & self.anchor
            if shared.sum() >= .85 * max(current.sum(), self.anchor.sum()):
                self.references.append((rgb.copy(), shared))
        return current
