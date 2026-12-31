"""Simulation-time limits for the diagnostic Color16 task only."""

FPS = 30
BASE_SECONDS = 90


def episode_seconds(counts):
    """Scale from 90 s for 8 items to 180 s for 16, rounding up to 15 s."""
    if (
        len(counts) != 4
        or any(type(n) is not int or not 0 <= n <= 4 for n in counts)
        or not sum(counts)
    ):
        raise ValueError("expected four colour counts, 0–4 each, 1–16 total")
    return max(BASE_SECONDS, 15 * ((3 * sum(counts) + 3) // 4))


def configure_probe(cfg, counts):
    cfg.color_counts = tuple(counts)
    cfg.episode_length_s = episode_seconds(cfg.color_counts)


def step_limit(env, counts, max_steps):
    """Never silently run a shorter controller or a different environment horizon."""
    limit = FPS * episode_seconds(counts)
    if tuple(env.cfg.color_counts) != tuple(counts) or env.max_episode_length != limit:
        raise ValueError("Color16 layout or episode horizon mismatch")
    if max_steps < limit:
        raise ValueError("expert step cap below Color16 horizon")
    return limit
