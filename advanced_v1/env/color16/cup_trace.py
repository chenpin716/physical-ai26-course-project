"""Unofficial single-lane Color16 cup orientation history. No policy input."""

import json

import torch


def excursions(up, steps, target_index, order):
    """Return contiguous tilted intervals, including those followed by recovery."""
    if len(up) != len(steps) + 1 or not torch.isfinite(up).all():
        raise ValueError("missing or nonfinite cup observations")
    # Use the V2 upright condition. Frame 0 precedes the first action.
    bad = (up <= 0.92).tolist()
    result = []
    for frame, tilted in enumerate(bad):
        if not tilted or (frame and bad[frame - 1]):
            continue
        end = frame + 1
        while end < len(bad) and bad[end]:
            end += 1
        if not frame:
            stage, active, phase = "initial", None, None
        else:
            index, phase = steps[frame - 1]
            active = order[index]
            if index < target_index:
                stage = "before_turn"
            elif index > target_index:
                stage = "later_transfer"
            elif phase < 4:
                stage = "pick"
            elif phase < 6:
                stage = "transport_lower"
            else:
                stage = "release_retreat"
        result.append(
            dict(
                first_frame=frame,
                last_frame=end - 1,
                active_uid=active,
                phase=phase,
                stage=stage,
                recovered=end < len(bad),
            )
        )
    return result


class CupTrace:
    def __init__(self, env, order, limit):
        self.order = tuple(order)
        self.cups = [uid for uid in order if uid.startswith(("orange_", "white_"))]
        self.steps = []
        if self.cups:
            self.assets = [env.scene[uid] for uid in self.cups]
            quat = self.assets[0].data.root_quat_w
            self.xy = quat.new_empty((limit + 1, len(self.cups), 2))
            self._capture()

    def _capture(self):
        # Copy only the two needed quaternion components, with no host sync in the loop.
        torch.stack(
            [a.data.root_quat_w[0, 1:3] for a in self.assets],
            out=self.xy[len(self.steps)],
        )

    def after_action(self, index, phase):
        if self.cups:
            self.steps.append((index, phase))
            self._capture()

    def save(self, folder):
        if not self.cups:
            return
        xy = self.xy[: len(self.steps) + 1].cpu()
        up = 1 - 2 * xy.square().sum(dim=2)
        data = {}
        for j, uid in enumerate(self.cups):
            events = excursions(up[:, j], self.steps, self.order.index(uid), self.order)
            data[uid] = dict(excursions=events, final_up=float(up[-1, j]))
        report = dict(official=False, valid_actions=len(self.steps), cups=data)
        with (folder / "cup_tilt.json").open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
