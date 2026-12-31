"""Calibrated RGB rim proposals from colour gradients at Adv 45 degrees."""

from functools import lru_cache
import cv2
import numpy as np
from camera.adv45 import VIEW, L


def edge_map(rgb):
    blur = cv2.GaussianBlur(rgb, (3, 3), 0.65)
    dx = cv2.Sobel(blur, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(blur, cv2.CV_32F, 0, 1)
    return np.clip((np.sqrt((dx**2 + dy**2).max(2)) - 14) / 82, 0, 1)


@lru_cache(maxsize=1)
def kernels():
    # The projection shears the lip in opposite directions across the image.
    y, x = np.mgrid[-26:27, -37:38]
    responses = []
    for shear in (-0.16, 0, 0.16):
        d = np.sqrt(((x - shear * y) / 31) ** 2 + (y / 22.4) ** 2)
        kernel = np.exp(-0.5 * ((d - 1) / 0.041) ** 2) * np.where(y < 1, 1, 0.52)
        kernel = kernel.astype("f")
        responses.append(kernel / kernel.sum())
    return tuple(responses)


def peaks(edge):
    # Search rows 221 to 359, plus 12-pixel nonmax and 26-pixel kernel halos.
    roi = edge[180:400]
    responses = [cv2.filter2D(roi, -1, k) for k in kernels()]
    response = np.maximum.reduce(responses)
    yy, xx = np.where(
        (response == cv2.dilate(response, np.ones((25, 41), np.uint8)))
        & (response > 0.39)
    )
    return [
        (x, y, float(response[y - 180, x]))
        for x, y in zip(xx, yy + 180)
        if 220 < y < 360 and 44 < x < 596
    ]


def ring(radius, count=96):
    a = np.arange(count) * np.pi * 2 / count
    return radius * np.column_stack([np.cos(a), np.sin(a), np.zeros_like(a)])


@lru_cache(maxsize=1)
def offsets():
    a = ring(L.BOWL_RADIUS)
    top = a
    side = np.array(
        [
            [s * L.BOWL_RADIUS, 0, -z]
            for s in (-1, 1)
            for z in np.linspace(0.003, 0.023, 10)
        ]
    )
    bottom = ring(0.038, 64)[5:28]
    return top, side, bottom


def sample(edge, p):
    return cv2.remap(edge, p.astype("f"), None, cv2.INTER_LINEAR)


def evaluate(edge, x, y):
    top, side, bottom = offsets()
    du, dv = np.mgrid[-4:5, -12:5].reshape(2, -1)
    uv = np.column_stack([x + du, y + dv]) + 0.5
    opts = []
    for k in range(4):
        height = 0.054 + k * L.BOWL_STACK_STEP
        xyz = VIEW.inverse(uv, L.TABLE_Z + height)
        points = np.vstack(
            [
                top,
                *[side - [0, 0, j * L.BOWL_STACK_STEP] for j in range(k + 1)],
                bottom - [0, 0, height],
            ]
        )
        vals = sample(edge, VIEW.project(xyz[:, None, :] + points) - 0.5)
        front, back = vals[:, :48].mean(1), vals[:, 48:96].mean(1)
        sides = vals[:, 96:-23].reshape(len(uv), k + 1, 2, 10).mean(3)
        foot = vals[:, -23:].mean(1)
        score = 0.32 * back + 0.16 * front + 0.23 * sides.mean((1, 2)) + 0.29 * foot
        j = score.argmax()
        opts.append(
            (score[j], k, uv[j], xyz[j], back[j], front[j], sides[j].mean(0), foot[j])
        )
    return sorted(opts, key=lambda t: -t[0])
