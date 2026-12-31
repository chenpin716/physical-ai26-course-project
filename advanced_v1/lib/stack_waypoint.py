"""Separate, offline destination prompt for confirmed stacks. No visibility claim."""
from placement import L, SLOTS, project, slot_mask


def stack_waypoint(episode):
    cue = episode.cue()
    if not episode.held or cue is None or cue.text != "Stack the bowl.":
        raise ValueError("no active stack transfer")
    color = episode.queue[0].color
    placed = episode.placed.get(color, [])
    if (color not in ("black", "gray") or cue.slot != f"slot/{color}/0"
            or not 1 <= cue.level <= 3 or len(placed) != cue.level
            or placed[-1] != cue.target or cue.uid in placed):
        raise ValueError("unconfirmed stack")
    # Match the existing bowl approach waypoint, raised one nesting step per bowl.
    height = L.BASKET_FLOOR_Z + .10 + cue.level * L.BOWL_STACK_STEP
    return slot_mask((480,640), project(*SLOTS[cue.slot], height), 5)
