"""Front view selection is per observation or plan, never a process-wide override."""

BASE = "color16-original"
ADV45 = "adv-front-45-v1"


def optics(profile):
    if profile == BASE:
        from color16 import closed_loop

        return closed_loop
    if profile == ADV45:
        from . import adv45

        return adv45
    raise ValueError("unknown front camera")
