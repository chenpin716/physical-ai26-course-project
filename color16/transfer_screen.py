"""Collection only. Reject a failed transfer as soon as its evidence is complete."""
import numpy as np


def demonstrated_mask(detector, front, uid, text, start, lift, end, source):
    """The export verifier and the streaming screen must see the same RGB frames."""
    from demo_identity import select_demonstrated
    from placement import project
    from temporal import StableAppearance

    if not 0 <= start < lift < end <= len(front):
        raise ValueError("incomplete RGB interval")
    local = StableAppearance(detector)
    for prior in range(max(0, start - 2), start):
        local.candidates(front[prior])
    rgb = front[start]
    candidates = list(local.candidates(rgb))
    later = [front[k] for k in np.linspace(lift, (lift + end) // 2, 7, dtype=int)]
    mask = select_demonstrated(rgb, later, uid.split("_")[0], candidates)
    if mask is None:
        from demo_identity import changed_sources
        changes = changed_sources(rgb, later, uid.split("_")[0], candidates)
        evidence = [round(value, 3) for value, _ in changes]
        raise ValueError(f"ambiguous RGB demonstration at {start} {uid}, changed fractions={evidence}")
    # Poses are an independent rejection test only. Never select or repair a mask.
    x, y, z = source
    u, v = map(round, project(x, y, z + (.05 if "cup" in text else .043)))
    if not (0 <= v < 480 and 0 <= u < 640 and
            mask[max(0, v-3):v+6, max(0, u-4):u+5].any()):
        raise ValueError(f"RGB demonstration disagrees with audit at {start} {uid}")
    return mask


class TransferScreen:
    """Keep only phase boundaries. The independent full export audit is still required."""

    def __init__(self, detector, initial):
        self.detector = detector
        self.initial = initial
        self.pick = None
        self.lift = None

    def transition(self, row, raw, retried, drift):
        # Both values are monotonic. No future placement can repair these failures.
        if retried:
            raise ValueError("grasp retry")
        if not 0 <= drift <= .008:
            raise ValueError("finished cup displaced")
        if row["phase"] == 0:
            if self.pick is not None:
                if self.lift is None or row["index"] != self.pick["index"] + 1:
                    raise ValueError("incomplete transfer")
                p = self.pick
                demonstrated_mask(self.detector, raw.front_prefix(), p["uid"], p["text"], p["step"],
                                  self.lift, row["step"], p["poses"][p["target"]])
            self.pick, self.lift = row, None
        elif row["phase"] == 4:
            uid = row["uid"]
            if self.pick is None or uid != self.pick["uid"]:
                raise ValueError("unpaired lift")
            if row["poses"][uid][2] - self.initial[uid][2] < .04:
                raise ValueError("target not lifted")
            self.lift = row["step"]
