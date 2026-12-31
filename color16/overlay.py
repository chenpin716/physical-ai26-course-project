"""Color16 visual prompt, shared by training and inference (CPU only)."""

import cv2
import numpy as np

CYAN = (0, 255, 255)  # RGB
OUTLINE_PX = 3
_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * OUTLINE_PX + 1,) * 2)


def overlay(front: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return a copy of RGB `front` with `mask` tinted 20% cyan and an opaque inner outline."""
    if not isinstance(front, np.ndarray) or front.dtype != np.uint8 or front.ndim != 3 or front.shape[2] != 3:
        raise ValueError("front must be a uint8 RGB array of shape (H, W, 3)")
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != front.shape[:2]:
        raise ValueError(f"mask must be a bool array of shape {front.shape[:2]}")
    # Sparse targets occupy a tiny fraction of the frame. Outside their
    # bounding rectangle the erosion input is identically zero.
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8)) if mask.size else (0, 0, 0, 0)
    if not w or not h:
        raise ValueError("mask must not be empty")

    # The image border counts as outside, so clipped masks still get a closed outline.
    out = front.copy()
    patch = out[y:y+h, x:x+w]
    mask = mask[y:y+h, x:x+w]
    interior = cv2.erode(mask.astype(np.uint8), _KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    # Integer 80/20 blend, rounded to nearest, so results are identical on every machine.
    patch[interior] = (4 * patch[interior].astype(np.uint16) + np.array(CYAN, np.uint16) + 2) // 5
    patch[mask & ~interior] = CYAN
    return out


def slot_mask(shape: tuple[int, int], xy: tuple[float, float], radius: float) -> np.ndarray:
    """Return a bool (H, W) disk centred on pixel `xy` = (x, y), clipped to the image."""
    size, center, r = np.asarray(shape), np.asarray(xy), np.asarray(radius)
    if size.shape != (2,) or size.dtype.kind not in "iu" or (size <= 0).any():
        raise ValueError("shape must be two positive integers (H, W)")
    if center.shape != (2,) or center.dtype.kind not in "iuf" or not np.isfinite(center).all():
        raise ValueError("xy must be two finite numbers (x, y)")
    # radius >= 1 guarantees a non-empty mask for any in-image centre.
    if r.shape != () or r.dtype.kind not in "iuf" or not np.isfinite(r) or r < 1:
        raise ValueError("radius must be a finite number >= 1")

    h, w = (int(v) for v in size)
    x, y = (float(v) for v in center)
    if not (0 <= x <= w - 1 and 0 <= y <= h - 1):
        raise ValueError(f"xy {(x, y)} is outside image of shape {(h, w)}")
    yy, xx = np.ogrid[:h, :w]
    return (xx - x) ** 2 + (yy - y) ** 2 <= float(r) ** 2
