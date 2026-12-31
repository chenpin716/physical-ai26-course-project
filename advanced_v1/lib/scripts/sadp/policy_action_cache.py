"""Keep each Pi0.5 environment on its current action chunk until it needs a new one."""

from collections import deque

import torch


class PolicyActionCache:
    def __init__(self, horizon: int):
        self.horizon = horizon
        self.queues: list[deque[torch.Tensor]] = []

    def reset(self, env_ids: list[int] | None = None) -> None:
        if env_ids is None:
            self.queues.clear()
        else:
            for env_id in env_ids:
                self.queues[env_id].clear()

    def next_action(self, num_envs: int, predict, horizons: list[int] | None = None) -> torch.Tensor:
        """Pop one action per env; refill empty envs, keeping ``horizons[e]`` (default ``self.horizon``) steps."""
        if len(self.queues) != num_envs:
            self.queues = [deque() for _ in range(num_envs)]
        missing = [env_id for env_id, queue in enumerate(self.queues) if not queue]
        if missing:
            chunks = predict(missing)
            for env_id, chunk in zip(missing, chunks, strict=True):
                keep = self.horizon if horizons is None else horizons[env_id]
                self.queues[env_id].extend(chunk[:keep].unbind(0))
        return torch.stack([queue.popleft() for queue in self.queues])
