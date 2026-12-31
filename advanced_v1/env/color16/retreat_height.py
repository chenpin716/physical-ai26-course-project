"""Per-lane retreat for a tall stack in the private single-lane probe."""
from color16.layout import L


def retreat_height(base, phase, level, *, fourth_only=False):
    if phase != 7 or level < (3 if fourth_only else 2):
        return base
    # Preserve the clearance achieved over a two-bowl stack at each extra level.
    return base + (level - 1) * L.BOWL_STACK_STEP
