"""Offline RGB-only evidence for weak rim matches in crowded scenes."""
import cv2
import numpy as np

from silhouette import SilhouetteRims


def supported_patch(rgb, hsv, x, y, kind):
    cup = kind == "cup"
    width, tol = (18, 6) if cup else (29, 8)
    height = 26 if cup else 10
    half = 10 if cup else 17
    patch = rgb[y:y+height, x-width-tol-1:x+width+tol+2]
    if patch.shape[:2] != (height, 2*(width+tol)+3):
        return False
    diff = cv2.absdiff(patch[:, 2:], patch[:, :-2])
    edges, thresh = (diff.max(axis=2), 24) if cup else (diff.mean(axis=2), 18)
    span = 2*tol+1
    side_scores = [(side.max(axis=1) > thresh).mean() for side in (edges[:, :span], edges[:, -span:])]
    if cup:
        if min(side_scores) < .75:
            return False
    else:
        if min(side_scores) < .7 or max(side_scores) < .85:
            return False
    hue, sat, val = cv2.split(hsv[y:y+height, x-half:x+half+1])
    if val.std() < (2.5 if cup else 4) or (not cup and y > 298):
        return False
    if cup:
        orange_ok = ((hue >= 6) & (hue <= 24) & (sat > 125) & (val > 120)).mean() >= .92
        white_ok = y >= 255 and ((sat < 45) & (val > 180)).mean() >= .92
        if min(side_scores) < .8:
            # One weak wall against a pale background needs stronger RGB evidence.
            return (white_ok and max(side_scores) >= .9
                    and ((sat < 45) & (val > 180)).mean() >= .98
                    and all((side.max(axis=1) > 18).mean() >= .9
                            for side in (edges[:, :span], edges[:, -span:])))
        return orange_ok or white_ok
    v_med = float(np.median(val))
    black_ok = v_med < 95 and ((sat < 115) & (val < 135)).mean() >= .90
    gray_ok = v_med >= 105 and ((sat < 75) & (val > 90) & (val < 215)).mean() >= .90
    return black_ok or gray_ok


class DenseRims(SilhouetteRims):
    def weak_rim_check(self, image, hsv):
        original = super().weak_rim_check(image, hsv)

        def verify(kind, x, y, score):
            if original(kind, x, y, score):
                return True
            if kind == "cup":
                return score >= .39 and supported_patch(image, hsv, x, y+5, kind)
            return score >= .31 and supported_patch(image, hsv, x, y, kind)

        return verify


def neutralize_warm_cast(image):
    """Estimate lighting from dark surfaces, never from labels or simulation state."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv[215:300,115:525])
    dark = s[(v > 28) & (v < 89) & (h >= 6) & (h <= 24)]
    if dark.size < 160 or np.percentile(dark, 65) < 105:
        return image
    h, s, v = cv2.split(hsv)
    neutral = (h >= 6) & (h <= 24) & (s < 160)
    glaze = neutral & (s > 100) & (v < 165)
    v[glaze] = np.rint(v[glaze] * .66).astype(np.uint8)
    s[neutral] = np.rint(s[neutral] * .45).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((h,s,v)), cv2.COLOR_HSV2RGB)


class LightingRims(DenseRims):
    def candidates(self, image):
        yield from super().candidates(neutralize_warm_cast(image))

    def peaks(self, image):
        for kind, x, y, score in super().peaks(image):
            if kind == "bowl" and .31 <= score < .55:
                # Recenter weak template peaks using two independently visible walls.
                strip = image[y:y+10, x-42:x+43]
                edges = cv2.absdiff(strip[:, 2:], strip[:, :-2]).mean(axis=(0,2))
                left = int(edges[2:21].argmax()) + 2
                right = int(edges[62:81].argmax()) + 62
                if 56 <= right-left <= 64 and min(edges[left], edges[right]) > 18:
                    x += round((left+right)/2) - 41
            yield kind, x, y, score
