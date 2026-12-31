"""Offline RGB cue for bowl and cup rims against changing backgrounds."""

import cv2
import numpy as np

from multi_rim import MultiHeightRims


class SilhouetteRims(MultiHeightRims):
    def weak_rim_check(self, image, hsv):
        _, sat, value = cv2.split(hsv)
        dark = ((sat < 115) & (value < 89)).astype(np.uint8)
        gray = ((sat < 75) & (value > 90) & (value < 215)).astype(np.uint8)
        centers = []
        for pixels in (dark, gray):
            stats = cv2.connectedComponentsWithStats(pixels)[2][1:]
            for x, y, w, h, area in stats:
                if not (57 <= w <= 68 and 23 <= h <= 40 and 217 <= y <= 278):
                    continue
                if not 0.65 <= area / (w * h) <= 0.94:
                    continue
                centers.append((x + w // 2, y, pixels))

        def supported(kind, x, y, score):
            if kind == "cup" and score >= 0.45:
                # Require both vertical sides of a front-view cup below the lip.
                patch = image[y + 6:y + 38, x - 21:x + 22]
                edges = cv2.absdiff(patch[:, 2:], patch[:, :-2]).mean(axis=2)
                rows = (edges > 12).sum(axis=0)
                left, right = rows[:7].max(), rows[-7:].max()
                # With a weak lip match, require a continuous edge on at least one side.
                return min(left, right) >= 20 and (score >= 0.50 or max(left, right) == len(edges))
            if kind != "bowl" or score < 0.40:
                return False
            # In the green basket the gray wall can merge with the backdrop.
            # Require both rim edges, an interior patch and a known bowl lane.
            if score >= 0.50 and 220 <= y <= 257 and min(abs(x-390), abs(x-457)) <= 10:
                patch = image[y+1:y+11, x-33:x+34]
                sides = cv2.absdiff(patch[:, 2:], patch[:, :-2]).mean(axis=(0, 2))
                if min(sides[:11].max(), sides[-11:].max()) >= 22:
                    if gray[y:y+12, x-21:x+22].mean() >= 0.95:
                        return True
            return any(
                abs(x - u) <= 5 and 2 <= y - v <= 10
                and pixels[y:y + 12, x - 21:x + 22].mean() >= 0.95
                for u, v, pixels in centers
            )

        return supported
