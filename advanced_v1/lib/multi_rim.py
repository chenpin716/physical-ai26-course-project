"""Offline rim calibration for short source columns, no runtime simulator inputs."""

import cv2
import numpy as np

from rim_proposals import RimProposals, _edges


def separated_by_basket(image, upper, lower):
    """A visible band of green basket wall separates two projected columns."""
    uy, ux = upper.nonzero()
    ly, lx = lower.nonzero()
    left = max(ux.min(), lx.min())
    right = min(ux.max(), lx.max()) + 1
    if right - left < 20:
        return False
    if ly.min() - uy.max() >= 4:
        band = image[uy.max()+1:ly.min(), left:right].astype(np.int16)
        r, g, b = band.transpose(2, 0, 1)
        wall = ((g - r > 24) & (g - b > 30) & (g > 100)).mean(axis=1) >= .8
        if bool((wall[2:] & wall[1:-1] & wall[:-2]).any()):
            return True
    # A bowl seated inside the green basket can project just above a foreground
    # level-1 table bowl (ly.min() - uy.max() < 4); distinguish via flanking green walls
    # and lateral offset (stacked bowls share nearly identical horizontal centres).
    if abs(float(ux.mean()) - float(lx.mean())) >= 4.0 and int(uy.min()) <= 264:
        y0, y1 = max(0, int(uy.min())), min(image.shape[0], int(uy.max()) + 1)
        for x0, x1 in ((max(0, int(ux.min()) - 28), max(0, int(ux.min()) - 10)),
                       (min(image.shape[1], int(ux.max()) + 11), min(image.shape[1], int(ux.max()) + 29))):
            if x1 - x0 >= 8:
                flank = image[y0:y1, x0:x1].astype(np.int16)
                r, g, b = flank.transpose(2, 0, 1)
                if ((g - r > 24) & (g - b > 30) & (g > 100)).mean() >= 0.45:
                    return True
    return False


class MultiHeightRims(RimProposals):
    def __init__(self, full, single, double):
        super().__init__(full)
        # A low rim has a different projected ellipse and background than a four-high stack.
        for reference, y in [(single, 278), (double, 262)]:
            for image in (reference, reference[:, ::-1]):
                edges = _edges(image)
                for x in (192, 453):
                    self.bank["bowl"].append(
                        edges[y - 7 : y + 8, x - 33 : x + 34].copy()
                    )

    def candidates(self, image):
        # Two projected rims in the same column must never prompt a lower bowl.
        proposals = list(super().candidates(image))
        # Compute each bowl center once. The mask is a small patch on a VGA canvas.
        centers = {}
        for item in proposals:
            if item.color in ("black", "gray"):
                x, y, w, h = cv2.boundingRect(item.mask.view(np.uint8))
                rows, cols = item.mask[y:y+h, x:x+w].nonzero()
                centers[id(item)] = ((cols+x).mean(), (rows+y).mean(), np.ptp(cols))
        for candidate in proposals:
            if candidate.color in ("black", "gray"):
                x, y, span = centers[id(candidate)]
                if any(
                    other.color in ("black", "gray")
                    # Distinct source and basket columns can be only 29 px apart.
                    # Compare horizontal centres within half an interior mask.
                    and abs(centers[id(other)][0] - x) < 0.5 * span
                    and centers[id(other)][1] < y
                    and not separated_by_basket(image, other.mask, candidate.mask)
                    for other in proposals
                    if other is not candidate
                ):
                    continue
            yield candidate
