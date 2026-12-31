"""Reserve unseen V1 test cases before any new training or rollout."""

from itertools import product
from random import Random
from .plan import PLAN
from .runner import read, store


def reserve():
    rng = Random(1218219)
    pools = {
        n: [a for a in product(range(5), repeat=4) if sum(a) == n]
        for n in (*range(1, 5), 8, 12, 16)
    }
    for p in pools.values():
        rng.shuffle(p)

    def cases(seed, sizes):
        used = {n: 0 for n in pools}
        rows = []
        for i, size in enumerate(sizes):
            p = pools[size]
            counts = p[used[size] % len(p)]
            used[size] += 1
            rows.append(dict(seed=seed + i, counts=list(counts), varied=True))
        return rows

    exam = cases(1219001, [1, 2, 3, 4] * 6 + [4] + [8] * 25 + [12] * 25 + [16] * 25)
    skills = cases(1220001, [1, 2, 3, 4] * 25 + [8, 12, 16] * 10)
    assert len({x["seed"] for x in read(PLAN) + exam + skills}) == 430
    return dict(skill_screen=skills, final=exam, minimum_per_group=23, group_size=25)


if __name__ == "__main__":
    store(PLAN.parent / "holdout.json", reserve())
