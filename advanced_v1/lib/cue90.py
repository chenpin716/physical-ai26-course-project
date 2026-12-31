"""Match the V1 closing overlay without delaying grip or lift evidence."""

from copy import deepcopy
from dataclasses import replace
from render44 import render
from transition72 import TimedPrompt


class AlignedPrompt(TimedPrompt):
    # All 1848 training transfers start the moving overlay 15 ticks after close.
    # Count observed past actions only. Never force a finger action or a lift.
    CLOSE_TICKS = 15

    def __init__(self, item, pick, placed, checkpoint):
        super().__init__(item, pick, placed, checkpoint)
        self.closed_ticks = 0
        self.display = None

    def observe(self, tick, front, q, previous_grip):
        result = super().observe(tick, front, q, previous_grip)
        if previous_grip > 0 or self.tracker.phase >= 4:
            return result
        self.closed_ticks += 1
        if self.tracker.phase == 2:
            # Preserve the last fixed-mask observation. The evidence tracker may
            # begin optical flow sooner than the visual input seen at training.
            self.display = deepcopy(self.tracker)
            return result
        moving = self.closed_ticks >= self.CLOSE_TICKS
        g = self.display.update(tick, front, self.revision, 3 if moving else 2, self.k)
        if not moving:
            g = replace(g, point=self.point, axis=self.axis)
        return g, render(front, g)
