"""Adv-only front camera design study. No scene mutation, rendering or model loading."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import json

import cv2
import numpy as np
from color16.closed_loop import _CAM_Q, _CAM_F, project_point
from color16.layout import BINS, L

OUT = Path(__file__).parent
TARGET = np.array([7.0, 2.86, 0.84])
DISTANCE = 1.90
PINCH_RADIUS = 0.057


@dataclass(frozen=True)
class Front:
    position: tuple
    quaternion: tuple

    def axes(self):
        w, x, y, z = self.quaternion
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )

    def project(self, xyz):
        camera = (np.asarray(xyz) - self.position) @ self.axes()
        if np.any(camera[..., 2] >= 0):
            raise ValueError("behind camera")
        return [320.0, 240.0] + camera[..., :2] * [_CAM_F, -_CAM_F] / (-camera[..., 2:])

    def inverse(self, uv, z):
        uv = np.atleast_2d(uv)
        ray = (
            np.column_stack(
                ((uv - [320.0, 240.0]) / [_CAM_F, -_CAM_F], -np.ones(len(uv)))
            )
            @ self.axes().T
        )
        return self.position + ray * ((z - self.position[2]) / ray[:, 2:])

    @classmethod
    def elevated(cls, degrees):
        angle = np.deg2rad(degrees)
        pos = TARGET + DISTANCE * np.array([0, np.cos(angle), np.sin(angle)])
        half = np.pi / 4 + angle / 2
        return cls(tuple(pos), (0.0, 0.0, np.cos(half), np.sin(half)))

    def ring(self, level):
        t = np.arange(360) * np.pi / 180
        center = [7.0, 2.94, L.TABLE_Z + 0.054 + level * L.BOWL_STACK_STEP]
        return self.project(
            center
            + PINCH_RADIUS * np.column_stack((np.cos(t), np.sin(t), np.zeros_like(t)))
        )

    def measure(self):
        # Geometry bounds only. No object poses read from a simulator.
        workspace = list(
            product(
                [L.TABLE_X[0] + L.TABLE_MARGIN, L.TABLE_X[1] - L.TABLE_MARGIN],
                [L.SPAWN_Y_MIN, L.ROBOT_XY[1] + L.REACH_RADIUS],
                [L.TABLE_Z, L.TABLE_Z + 0.16],
            )
        )
        for x, y, w, d in BINS.values():
            workspace.extend(
                product(
                    [x - w / 2, x + w / 2],
                    [y - d / 2, y + d / 2],
                    [L.TABLE_Z, L.TABLE_Z + 0.22],
                )
            )
        pixels = self.project(workspace)
        margin = np.min(np.minimum(pixels, [639, 479] - pixels), axis=0)
        levels = np.array([np.ptp(self.ring(k)[:, 1]) for k in range(4)])
        predicted = self.project(
            [[7, 2.94, L.TABLE_Z + 0.054 + k * L.BOWL_STACK_STEP] for k in range(4)]
        )
        return dict(
            position=list(self.position),
            opengl_wxyz=list(self.quaternion),
            vertical_span_px=levels.tolist(),
            span_at_224=(levels * 224 / 640).tolist(),
            adjacent_center_gap_px=abs(np.diff(predicted[:, 1])).tolist(),
            minimum_frame_margin_xy_px=margin.tolist(),
        )


def main():
    views = {"Current": Front(L.FRONT_POSITION, tuple(_CAM_Q))}
    views.update({f"{deg} deg": Front.elevated(deg) for deg in [30, 40, 45, 50, 60]})
    cols = ["Current", "30 deg", "45 deg", "60 deg"]
    canvas = np.full((374, 920, 3), 248, np.uint8)

    def label(x, y, s, scale=0.56):
        cv2.putText(
            canvas,
            s,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (58, 46, 34),
            1,
            cv2.LINE_AA,
        )

    label(
        18,
        28,
        "Adv  /  Predicted grasp ring at 640 x 480    |    Geometry only, no occlusion",
        0.61,
    )
    label(18, 64, "Single bowl", 0.52)
    label(18, 220, "Top of four", 0.52)
    stats = {}
    xyz = np.array(list(product([6.58, 7.0, 7.42], [2.60, 2.94, 3.10], [0.78])))
    for name, v in views.items():
        uv = v.project(xyz)
        if name == "Current":
            np.testing.assert_allclose(uv, [project_point(*p) for p in xyz], atol=1e-9)
        np.testing.assert_allclose(v.inverse(uv, 0.78), xyz, atol=1e-9)
        np.testing.assert_allclose(v.axes().T @ v.axes(), np.eye(3), atol=1e-10)
        stats[name] = v.measure()
        if name not in cols:
            continue
        x = cols.index(name) * 220 + 139
        label(x - 35, 86, name)
        for k, y in [(0, 136), (3, 278)]:
            contour = v.ring(k)
            curve = np.rint((contour - contour.mean(0)) * 1.6 + [x, y]).astype(np.int32)
            cv2.polylines(canvas, [curve], True, (161, 99, 10), 2, cv2.LINE_AA)
            for p in curve[::15]:
                cv2.circle(canvas, p, 3, (42, 137, 209), -1, cv2.LINE_AA)
            span = stats[name]["vertical_span_px"][k]
            label(x - 35, y + 64, f"{span:.1f} px")
    label(
        18,
        365,
        "24 candidate directions, radius 57 mm. Vertical spans are native pixels. Same display scale.",
        0.47,
    )
    assert cv2.imwrite(str(OUT / "rings.png"), canvas)
    (OUT / "geometry.json").write_text(json.dumps(stats, indent=2) + "\n")
    for name, m in stats.items():
        print(
            name,
            "pos",
            np.round(m["position"], 4),
            "span",
            np.round(m["vertical_span_px"], 2),
            "gap",
            np.round(m["adjacent_center_gap_px"], 2),
            "margin",
            np.round(m["minimum_frame_margin_xy_px"], 1),
        )


if __name__ == "__main__":
    main()
