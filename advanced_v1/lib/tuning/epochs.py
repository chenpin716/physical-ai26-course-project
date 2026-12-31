"""One optimizer run, shuffled passes and predeclared EMA snapshots."""

import math

EPOCHS = 3


def milestones(per_epoch):
    if per_epoch < 4:
        raise ValueError("too few steps")
    return {
        per_epoch // 4: "epoch025",
        per_epoch // 2: "epoch050",
        per_epoch: "epoch1",
        2 * per_epoch: "epoch2",
        3 * per_epoch: "epoch3",
    }


def rate(step, total):
    if not 1 <= step <= total:
        raise ValueError("invalid step")
    warm = max(1, total // 20)
    progress = max(0, step - warm) / max(1, total - warm)
    return 1e-4 * min(1.0, step / warm) * (0.55 + 0.45 * math.cos(math.pi * progress))
