"""Causal estimate of Pick -> Place instruction timing, never a motion command."""

from pathlib import Path
import json
import numpy as np
from hybrid.motion import fk
from hybrid.vision import Reobserve
from online69 import PolicyPrompt

# Tables replayed separately with raw front RGB. Not part of the fit.
PANEL = {1, 2, 3, 10, 20, 102, 137, 139, 198}


def signals(q, cup):
    nodes, rotation, _ = fk(q[..., :7])
    return nodes[:, -1, 2] + rotation[:, 2, 2] * (0.081 if cup else 0.087)


def features(z0, z, v, cup):
    return np.array(
        [
            1.0,
            float(cup),
            (z0 - 0.85) * 10,
            (z - 0.93) * 100,
            v * 100,
            float(cup) * v * 100,
        ]
    )


def collect(row):
    p = Path(row["path"])
    events = json.loads((p / "result.json").read_text())["phases"]
    with np.load(p / "actions.npz") as saved:
        q = saved["q"].astype(float)
    for k in range(0, len(events), 8):
        cup = "cup" in events[k]["text"]
        a = events[k + 2]["frame"] + 1
        edge = events[k + 4]["frame"]
        z = signals(q[a : edge + 9], cup)
        yield (
            cup,
            np.stack(
                [features(z[0], z[j], z[j] - z[j - 1], cup) for j in range(1, len(z))]
            ),
            edge - a - 2,
        )


def fit(dataset):
    x = []
    y = []
    for _, seq, t in dataset:
        # Predict the next frame's cue from the current frame and its history.
        x.extend(seq)
        y.extend(np.arange(len(seq)) >= t)
    x, y = np.array(x), np.array(y)
    w = np.zeros(x.shape[1])
    for _ in range(24):
        pred = 1 / (1 + np.exp(np.clip(-x @ w, -60, 60)))
        grad = x.T @ (pred - y) + w
        hess = x.T @ ((pred * (1 - pred))[:, None] * x) + np.eye(len(w))
        w -= np.linalg.solve(hess, grad)
    return w


if __name__ == "__main__":
    from build69 import direct

    rows = direct()
    train = [data for i, r in rows.items() if i not in PANEL for data in collect(r)]
    coef = fit(train)
    print("fit", len(train), coef)
    assert coef[3] > 0
    with Path("switch.json").open("w") as f:
        json.dump(dict(weights=coef.tolist(), excluded=sorted(PANEL), n=len(train)), f)
    for i in sorted(PANEL):
        print(
            i,
            [
                int(np.argmax(seq @ coef >= 0) - t)
                if np.any(seq @ coef >= 0)
                else "miss"
                for _, seq, t in collect(rows[i])
            ],
        )


class TimedPrompt(PolicyPrompt):
    """Delay a cue until both the existing lift evidence and the timing test pass."""

    def __init__(self, item, pick, placed, checkpoint):
        super().__init__(item, pick, placed, checkpoint)
        params = json.loads(Path(__file__).with_name("switch.json").read_text())
        self.weights = np.asarray(params["weights"], float)
        if self.weights.shape != (6,) or not np.isfinite(self.weights).all():
            raise ValueError("invalid switch model")
        self.cup = item.kind == "cup"
        self.first_z = None
        self.last_z = None

    def observe(self, tick, front, q, previous_grip):
        was_ready = self.ready
        result = super().observe(tick, front, q, previous_grip)
        if not was_ready and previous_grip < 0:
            z = float(signals(q[None], self.cup)[0])
            if not np.isfinite(z):
                raise Reobserve("invalid joint observation")
            if self.first_z is None:
                self.first_z = self.last_z = z
            if self.ready:
                x = features(self.first_z, z, z - self.last_z, self.cup)
                self.ready = bool(x @ self.weights >= 0)
            self.last_z = z
        return result
