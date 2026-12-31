"""Development-only RGB rim proposals at native front-camera resolution."""
import cv2
import numpy as np


def _edges(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gx, gy = cv2.spatialGradient(gray)
    return np.dstack((gx, gy)).astype(np.float32).clip(-65, 65)


class RimProposals:
    def __init__(self, reference):
        g = _edges(reference)
        self.bank = {}
        self.match_pool = None
        # Crop rim templates on the calibration frame, never use run-time slot locations.
        for kind, width, centers in (
            ("cup", 20, [(135, 259), (251, 259), (299, 259), (347, 259),
                        (395, 259), (509, 259), (276, 272), (370, 272)]),
            ("bowl", 33, [(192, 231), (453, 231)]),
        ):
            base = [g[y-7:y+8, x-width:x+width+1].copy() for x, y in centers]
            # Add 1.08x-scaled copies of calibration templates for closer 2D-placed front objects.
            scaled = []
            for t in base:
                nh = int(round(t.shape[0] * 1.08)) | 1
                nw = int(round(t.shape[1] * 1.08)) | 1
                scaled.append(cv2.resize(t, (nw, nh), interpolation=cv2.INTER_LINEAR))
            self.bank[kind] = base + scaled

    def peaks(self, image):
        edges = _edges(image)
        for kind, templates in self.bank.items():
            y0, y1 = (248, 290) if kind == "cup" else (220, 300)
            # Pad search margins by max template half-size so multi-scale outputs align at (x, y).
            max_th = max(t.shape[0] for t in templates)
            max_tw = max(t.shape[1] for t in templates)
            py, px = max_th // 2, max_tw // 2
            x0, x1 = 85, 555
            out_h, out_w = y1 - y0, x1 - x0
            score = np.full((out_h, out_w), -1.0, dtype=np.float32)
            def match(t):
                th, tw = t.shape[:2]
                ry, rx = th // 2, tw // 2
                crop = edges[y0 - ry : y1 + (th - 1 - ry), x0 - rx : x1 + (tw - 1 - rx)]
                return cv2.matchTemplate(crop, t, cv2.TM_CCORR_NORMED)

            # Consume results in bank order so ties and masks match sequential inference.
            results = map(match, templates) if self.match_pool is None else self.match_pool.map(match, templates)
            for res in results:
                np.maximum(score, res, out=score)
            peaks = cv2.dilate(score, np.ones((13, 29), np.uint8))
            yy, xx = np.nonzero((score == peaks) & (score >= 0.30))
            for y, x in zip(yy, xx):
                yield kind, int(x + x0), int(y + y0), float(score[y, x])

    def weak_rim_check(self, image, hsv):
        return lambda kind, x, y, score: False

    def candidates(self, image):
        from color16.tracker import Candidate

        if image.dtype != np.uint8 or image.shape != (480, 640, 3):
            raise ValueError("expected 640x480 RGB front frame")
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        corroborated = self.weak_rim_check(image, hsv)
        selected = []
        for kind, x, y, score in sorted(self.peaks(image), key=lambda p: -p[-1]):
            if score < 0.55 and not corroborated(kind, x, y, score):
                continue
            if any(
                abs(x - xx) < 21
                and abs(y - yy) < (10 if kind == "bowl" else 35 if kk == kind else 12)
                for kk, xx, yy in selected
            ):
                continue
            # Restrict the cue to a conservative interior patch. Keep uncertain pixels out.
            w, h = (10, 30) if kind == "cup" else (21, 12)
            area = np.s_[y:y+h, x-w:x+w+1]
            hue, sat, val = cv2.split(hsv[area])
            if kind == "cup":
                allowed = {"orange": (hue >= 6) & (hue <= 24) & (sat > 125) & (val > 120),
                           "white": (sat < 38) & (val > 175)}
            else:
                v_med = float(np.median(val))
                allowed = {
                    "black": ((sat < 115) & (val < 135)) if v_med < 95 else np.zeros_like(val, bool),
                    "gray": ((sat < 75) & (val > 90) & (val < 215)) if v_med >= 105 else np.zeros_like(val, bool),
                }
            for color, pixels in allowed.items():
                if pixels.mean() < 0.80:
                    continue
                mask = np.zeros(image.shape[:2], bool)
                mask[area] = pixels
                selected.append((kind, x, y))
                yield Candidate(color, mask)
